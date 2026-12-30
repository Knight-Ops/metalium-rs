//! Grouped products: pages of rows, each page by the block its id names.

use tt_isa::dm::record::{self, TensorRef};
use tt_isa::dm::{TILE_DATA, TILE_SLOT};

use super::block_model::chunk_plan;
use super::routed::{break_between, ChosenBlocks, IndexedJobs, NamedBy, Routed};
use crate::graph::{OpDesc, TileDesc};
use crate::job::{in_rounds, names, records, rewrite_lists, write_bytes};
use crate::matmul::{self, Arithmetic, PackLayout, Staging};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::layout::Layout;
use crate::tensor::work::{blocks, Job, Step, Work};
use crate::tensor::{DramTensor, Elem};
use crate::tile_op::matmul::{result_elem, Plan};

/// What a grouped product ([`crate::session::Session::matmul_grouped`]) is of: `a`'s pages of rows,
/// each multiplied by the block of `b` (`block` tiles of its columns or rows, `mode`) that the page's
/// row of `pid` names.
#[derive(Copy, Clone, Debug)]
pub struct Grouped<'a> {
    pub a: &'a DramTensor,
    pub b: &'a DramTensor,
    /// I32 `[pages, 1]`.
    pub pid: &'a DramTensor,
    pub block: usize,
    pub mode: Routed,
    /// The pages that name this block or one past it hold no tokens: they read nothing and their rows
    /// are undefined, but the last page's (the slot a pick not on the card reads).
    pub skip: Option<usize>,
}

/// A **grouped** product (`docs/guide/mixture-of-experts.md`):
/// `a`'s tile rows are pages, each up to 32 tokens routed to one expert, and page `p` is multiplied
/// by the block of `b` that row `p` of `pages`' indices names on the card (an `[P, 1]` I32 tensor). `Columns`:
/// `[32, K] @ [K, block 32]`, a mixture-of-experts layer's `gate` or `up` for the page's expert,
/// into tile row `p` of a `[P 32, block 32]` result. `Rows`: `[32, block 32] @ [block 32, N]`, its
/// `down`, into tile row `p` of a `[P 32, N]` result. Each page is the plain product of its tile
/// row against block 0, its jobs' gathers then read the page's block
/// ([`record::GATHER_INDEXED`], [`ChosenBlocks::route`]), so a page streams its expert's weights once
/// for all its tokens, where a [`super::routed::RoutedProduct`] streams a token's experts once a token. An
/// index at or past `b`'s blocks stops the mover (`DOMAIN`) before it reads: a page of no tokens
/// names a block the caller keeps zero, or any valid one (its rows are never read).
///
/// With `skip` (`docs/guide/mixture-of-experts.md`), a page whose id is that block or past it holds
/// no tokens (`route::Unused::ZeroBlock`'s id): it reads neither `A` nor `B`
/// ([`record::GATHER_INDEXED`]'s skip word) and its rows of the result are undefined, its kernels
/// run on what their slots hold. The last page, always unused, is still read and computed as named:
/// its last row is the slot every pick not on the card reads (a zero row against a zero weight).
/// Unless `skip` is `b`'s blocks (`route::Unused::Skipped`: one card, no zero block, no pick off
/// the card): then its id names no block and it is skipped as the others are.
///
/// With `dense` (`docs/guide/storage-formats.md`), the result is not tiles but its rows laid
/// dense, as [`crate::index::dense_rows_jobs`] lays a table's (`[pages 32, ceil(N / 1024)]`
/// slots of 1,024 datums, row `r`'s datums in order in tile row `r`'s slots), for
/// [`crate::index::select_dense_jobs`] to pick rows from with no copy: each page's 32 rows are
/// written into their slots by its runs' writers, as [`RowsWrite`] says. With the untilize only
/// the pack and the writes differ: the reads (blocking, order, `A` held) and every datum computed
/// are the tiled product's, so the bits are its own. Face rows also narrow the runs to
/// [`FACE_ROWS_RUN`] tile columns, the same datums (`K` whole). An FP32 result with `K` whole in
/// `Dst` only.
#[derive(Clone, Copy)]
pub(crate) struct GroupedProduct<'a> {
    pub a: &'a DramTensor,
    pub b: &'a DramTensor,
    pub pages: ChosenBlocks<'a>,
    pub how: Arithmetic,
    pub out: matmul::Out,
    pub skip: Option<usize>,
    pub dense: Option<RowsWrite>,
    pub units: usize,
}

/// The most tile columns a run of a grouped product written as face rows
/// ([`RowsWrite::FaceRows`]) packs: its 64 writes a tile and its reads fit one packet with the
/// block's credits ([`tt_isa::dm::LIST_MAX`] entries). `K` is whole in `Dst`, so a narrower run
/// gives the same datums.
pub(crate) const FACE_ROWS_RUN: usize = 4;

/// What a [`GroupedProduct`] comes to, checked.
struct Pages {
    count: usize,
    /// `[K, N]` tiles of each page's product.
    kn: [usize; 2],
    /// The blocks `b` has.
    bound: usize,
}

impl GroupedProduct<'_> {
    pub(crate) fn work(&self, alloc: &mut DramAlloc) -> Result<Work> {
        let face_rows = self.dense == Some(RowsWrite::FaceRows);
        self.work_in_runs(alloc, face_rows.then_some(FACE_ROWS_RUN))
    }

    /// The product with its runs at most `widest` tile columns.
    pub(in crate::tensor) fn work_in_runs(
        &self,
        alloc: &mut DramAlloc,
        widest: Option<usize>,
    ) -> Result<Work> {
        let pages = self.check()?;
        let plan = self.page_plan(&pages, widest)?;
        let (rows, [_, nt]) = (pages.count * 32, pages.kn);
        let c = match self.dense {
            None => DramTensor::alloc_elem(alloc, rows, nt * 32, result_elem(self.out))?,
            // A slot a row for every 32 tile columns ([`crate::index::dense_rows_jobs`]).
            Some(_) => DramTensor::alloc_elem(alloc, rows * 32, nt.div_ceil(32) * 32, Elem::F32)?,
        };
        let name = match self.dense {
            None => "grouped matmul",
            Some(_) => "grouped matmul to dense rows",
        };
        let mut desc = OpDesc::new(name, [self.a, self.b, self.pages.ids], [&c]);
        // Each unit's jobs in order, each with its page.
        let units = self.units.max(1);
        let mut per_unit: Vec<Vec<(usize, Job)>> = vec![Vec::new(); units.min(pages.count)];
        for p in 0..pages.count {
            let (jobs, access) = self.page_jobs(&plan, &pages, p, &c)?;
            per_unit[page_unit(p, pages.count, units)].extend(jobs.into_iter().map(|job| (p, job)));
            desc = desc.with_tile(access);
        }
        let (page_of, mut jobs): (Vec<_>, Vec<_>) = in_rounds(per_unit, units).into_iter().unzip();
        break_between(&mut jobs, &page_of, units, "grouped pages' break");
        Ok(Work { out: c, jobs, desc })
    }

    /// Refuse operands no grouped product has.
    fn check(&self) -> Result<Pages> {
        let GroupedProduct { a, b, skip, .. } = *self;
        let ChosenBlocks {
            ids: pid,
            mode,
            tiles: block,
            ..
        } = self.pages;
        let route = self.how.route;
        a.expect("a grouped matmul", Elem::of_operand(route.packed_a()))?;
        b.expect("a grouped matmul", Elem::of_operand(route.packed_b()))?;
        let whole = |t: &DramTensor| t.rows % 32 == 0 && t.cols % 32 == 0;
        let [br, bc] = b.grid();
        let count = a.rows / 32;
        let fit = block > 0
            && match mode {
                Routed::Columns => a.cols == b.rows && bc % block == 0,
                Routed::Rows => a.cols == block * 32 && br % block == 0,
            };
        let (kn, bound) = match mode {
            Routed::Columns => ([br, block], bc / block.max(1)),
            Routed::Rows => ([block, bc], br / block.max(1)),
        };
        if !fit || !whole(a) || !whole(b) || count == 0 || bound == 0 {
            return Err(TensorError::Shape(format!(
                "a grouped matmul: pages [{}, {}] against [{}, {}] in blocks of {block} tiles \
                 ({mode:?}): whole tile rows of `A`, whole blocks of `B`",
                a.rows, a.cols, b.rows, b.cols
            )));
        }
        if pid.elem != Elem::I32 || pid.rows < count {
            return Err(TensorError::Shape(format!(
                "a grouped matmul of {count} pages: their ids an I32 [pages, 1] tensor, not {:?} \
                 [{}, {}]",
                pid.elem, pid.rows, pid.cols
            )));
        }
        if let Some(skip) = skip.filter(|s| !(1..=bound).contains(s)) {
            return Err(TensorError::Shape(format!(
                "a grouped matmul skipping pages that name block {skip} or past: 1 to {bound}"
            )));
        }
        Ok(Pages { count, kn, bound })
    }

    /// One page's product, as one unit runs it.
    ///
    /// A page's blocks all on one unit, in a row, its `A` held across them
    /// (`record::GATHER_A_RESIDENT`, `K` whole): the page reads its `A` once and its block once.
    /// Its blocks dealt over the units instead read its `A` once a block (18 times a page at Inkling 2
    /// Mini's `gate`, 518 of a product's 811 MB, profile `1797668322`). Pages go to units in turn but
    /// the last ([`page_unit`]), a unit's pages one after another.
    ///
    /// A `B` laid by column is read by column, each of a job's columns in pieces of up to 16 KiB, and
    /// the page's id once, by its first job: against a request a tile, 0.38 (one unit reading) to 0.77
    /// (120) of a page's time at Qwen4's shapes (card 0, `1797737273`;
    /// `docs/guide/mixture-of-experts.md`). `K` whole only: a `K` block is a part of a column.
    fn page_plan(&self, pages: &Pages, widest: Option<usize>) -> Result<Plan> {
        let Arithmetic { route, fidelity } = self.how;
        let [kt, nt] = pages.kn;
        let [k, n] = [kt * 32, nt * 32];
        // `K` blocks never cross one of `B`'s row blocks (`Rows`: `K` is one block, so any cut of it
        // from 0 does not).
        let (_, need, [mc, kc, nc]) = chunk_plan([32, k, n], route, fidelity, 1, false, None)?;
        crate::l1::note_planned(crate::l1::Planned { top: 0, need });
        if self.dense.is_some() && (self.out != matmul::Out::Fp32 || kc < kt) {
            return Err(TensorError::Shape(format!(
                "a grouped matmul written as dense rows: an FP32 result with `K` whole in `Dst`, \
                 not {:?} with [32, {k}] @ [{k}, {n}] in `K` blocks of {kc} tiles",
                self.out
            )));
        }
        let nc = widest.map_or(nc, |w| nc.min(w));
        Ok(Plan {
            tiles: [1, kt, nt],
            m: 32,
            block: blocks([1, nt], [mc, nc], 1),
            k_block: kc,
            staging: Staging::Slots,
            units: 1,
            route,
            fidelity,
            allow_mop: false,
            thin: 0,
            resident_a: true,
            b_by_column: self.b.placement.layout() == Layout::ByColumn && kc == kt,
            col_runs: None,
            unpack_b: false,
            packed_a: None,
            stream_k: false,
            busy: Vec::new(),
            deal: None,
            out: self.out,
            pack: match self.dense {
                Some(RowsWrite::Untilize) => PackLayout::Rows,
                Some(RowsWrite::FaceRows) | None => PackLayout::Tiles,
            },
            share: None,
        })
    }

    /// Page `p`'s jobs, all one unit's, each gather reading the block that the page's id names.
    fn page_jobs(
        &self,
        plan: &Plan,
        pages: &Pages,
        p: usize,
        c: &DramTensor,
    ) -> Result<(Vec<Job>, TileDesc)> {
        let mut ra = self.a.tensor_ref();
        ra.first += (p * self.a.grid()[1]) as u32;
        // Dense rows: the scatters name the result's first tile and are then made writes of the
        // page's rows (`dense_row_writes`).
        let mut rc = c.tensor_ref();
        if self.dense.is_none() {
            rc.first += (p * pages.kn[1]) as u32;
        }
        let mut jobs = Vec::new();
        let refs = [ra, self.b.tensor_ref(), rc];
        let access = plan.push_jobs(&mut jobs, refs, [false; 2])?;
        if let Some(how) = self.dense {
            dense_row_writes(&mut jobs, rc, p, c, how)?;
        }
        let used = p + 1 < pages.count;
        let named = NamedBy {
            row: p,
            bound: pages.bound,
            skip: self.skip.filter(|&s| used || s == pages.bound),
            read_once: plan.b_by_column,
        };
        self.pages.route(&mut jobs, named)?;
        Ok((jobs, access))
    }
}

/// The unit that runs page `p` of a grouped product's `pages` ([`GroupedProduct`]): the pages in
/// turn, but the last to the unit least likely to hold a page that is read. A route table's used
/// pages come first and the last page is always read (it is never skipped), so that is, of the
/// units with the fewest pages, the one whose latest page is furthest on: the first idle unit, or
/// the last unit once every unit has one. No unit gets more pages than in turn, and no more of
/// them used, however many are (`the_last_page_goes_where_no_used_one_is`).
pub(crate) fn page_unit(p: usize, pages: usize, units: usize) -> usize {
    match p + 1 == pages {
        true => p.min(units - 1),
        false => p % units,
    }
}

/// How a grouped product written as dense rows ([`GroupedProduct`]'s `dense`) gets each run's
/// rows into their slots. Both write the same bytes to the same places.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RowsWrite {
    /// The kernel packs its tiles as ever ([`matmul::PackLayout::Tiles`]); the writer writes
    /// each tile's 32 rows as their two 64-byte face rows: 64 writes a tile. What ttsim runs (it
    /// refuses the untilize), and on the card the untilize's cross-check; 64-byte writes are
    /// slow there (`docs/learnings/performance-log.md`).
    FaceRows,
    /// The kernel packs a run's tile row as 32 row-major rows, the packer's untilize
    /// ([`matmul::PackLayout::Rows`]), and the writer writes each row's piece of a slot in one
    /// write: 32 writes a run of up to 32 tile columns. Silicon only (`step369_pack_rows`).
    Untilize,
}

/// `jobs`' scatters of `rc` (one tile row of a page's result, from slots `stride` apart) made the
/// writes of page `page`'s rows into `dense` ([`crate::index::dense_rows_jobs`]' layout: tile row
/// `r` of the result is slot row `32 page + r`, its tile column `j` at slot `j / 32`, datums
/// `32 (j % 32)..`), as `how` says, from the same slots on the same writer. Refused by name where
/// a record names `rc` in any other way, or a scatter is not one tile row.
pub(crate) fn dense_row_writes(
    jobs: &mut [Job],
    rc: TensorRef,
    page: usize,
    dense: &DramTensor,
    how: RowsWrite,
) -> Result<()> {
    // A tile row's 32 FP32 datums.
    const ROW: u64 = 32 * 4;
    let refuse = |why: String| {
        Err(TensorError::Shape(format!(
            "a grouped matmul written as dense rows: {why}"
        )))
    };
    rewrite_lists(jobs, |scatter, out| {
        if !names(scatter, &rc) {
            out.extend(scatter);
            return Ok(());
        }
        let kind = scatter[0][0];
        let [_, at, stride, i0, rows, j0, cols, _] = scatter[0].map(u64::from);
        if kind != record::SCATTER || i0 != 0 || rows != 1 {
            return refuse(format!(
                "its record {kind:#x} names its result other than as one tile row's scatter"
            ));
        }
        let mut turn = 0;
        // Row `r`'s datums from `32 j + skip` on, `len` bytes from L1 `from`.
        let mut write = |r: u64, j: u64, skip: u64, from: u64, len: u64| {
            let to = dense.tile(32 * page + r as usize, (j / 32) as usize);
            let place = TILE_DATA + (j % 32) * ROW + 4 * skip;
            out.push(write_bytes(from, to, place..place + len, turn));
            turn += 1;
        };
        match how {
            // Tile row `r` is face row `r % 16` of faces `2 (r / 16)` and `+ 1`.
            RowsWrite::FaceRows => {
                for k in 0..cols {
                    for r in 0..32 {
                        for half in 0..2 {
                            let face = 2 * (r / 16) + half;
                            let from = at + k * stride + (face * 256 + r % 16 * 16) * 4;
                            write(r, j0 + k, 16 * half, from, ROW / 2);
                        }
                    }
                }
            }
            // Row `r` of the run's block at `at + r 128 cols`, each piece within one slot.
            RowsWrite::Untilize => {
                if stride != TILE_SLOT {
                    return refuse(format!("its outputs {stride} bytes apart, not a slot"));
                }
                let pitch = cols * ROW;
                for r in 0..32 {
                    let mut j = j0;
                    while j < j0 + cols {
                        let end = (j0 + cols).min((j / 32 + 1) * 32);
                        write(r, j, 0, at + r * pitch + (j - j0) * ROW, (end - j) * ROW);
                        j = end;
                    }
                }
            }
        }
        Ok(())
    })
}

/// What a grouped product's jobs ([`GroupedProduct`]) read and write, unit by unit, with the
/// pages' ids `pid` as the card would find them: each [`record::GATHER_INDEXED`] resolved by its
/// index (a skipped page's to nothing), each list counted as the movers expand it
/// ([`crate::profile_mode::OpBytes`]). The host's count: a capture's own count reads every index as 0.
pub(crate) fn grouped_bytes(
    jobs: &[Job],
    units: usize,
    pid: &[u32],
    idx_slot: u64,
) -> Vec<crate::profile_mode::OpBytes> {
    let units = units.max(1);
    let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
    // The tile row of the ids each unit's index slot holds.
    let mut held = vec![0usize; units];
    for (j, job) in jobs.iter().enumerate() {
        let u = j % units;
        for step in job {
            let Step::List { entries, .. } = step else {
                continue;
            };
            for rec in records(entries) {
                match rec[0][0] {
                    record::READ_RUN if u64::from(rec[0][3]) == idx_slot => {
                        held[u] = rec[0][1] as usize;
                        per_unit[u].count(rec);
                    }
                    record::GATHER_INDEXED => {
                        let row0 = held[u] * 32;
                        let mut index = |at: u32| {
                            let w = (u64::from(at) - idx_slot - TILE_DATA) / 4;
                            let (face, r) = (w / 256, (w % 256) / 16);
                            pid.get(row0 + (face / 2 * 16 + r) as usize)
                                .copied()
                                .unwrap_or(u32::MAX)
                        };
                        if let Ok(g) = record::indexed_gather(rec, &mut index) {
                            per_unit[u].count(&g);
                        }
                    }
                    _ => per_unit[u].count(rec),
                }
            }
        }
    }
    per_unit
}

/// [`GroupedProduct::work`] of `of`, run as `on` says.
pub(crate) fn matmul_grouped(
    alloc: &mut DramAlloc,
    of: &Grouped<'_>,
    on: IndexedJobs,
    dense: Option<RowsWrite>,
) -> Result<Work> {
    let product = GroupedProduct {
        a: of.a,
        b: of.b,
        pages: ChosenBlocks {
            ids: of.pid,
            slot: on.slot,
            mode: of.mode,
            tiles: of.block,
        },
        how: on.how,
        out: on.out,
        skip: of.skip,
        dense,
        units: on.units,
    };
    product.work(alloc)
}
