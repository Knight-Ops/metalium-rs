//! The route table of a grouped mixture-of-experts product
//! (`docs/guide/mixture-of-experts.md`): a prompt chunk's picks,
//! counting-sorted by expert into **pages** of up to 32 picks, every page one expert's, on the
//! card and with no host read. [`Session::matmul_grouped`] then multiplies page `p` (a tile row of
//! the rows [`RoutePages::page_rows`] gathers) by the expert block [`RoutePages::page_ids`] names.
//!
//! Integer work, exact and deterministic: no numeric contract applies. No table of tokens by experts is made: each
//! tile row of tokens counts its picks of every expert, a cumulative sum down the tile rows says how many an expert
//! has before each and in all, a prefix sum over the experts gives each its first page, and each tile row then walks
//! its tokens, every pick taking its expert's next slot (`crate::sfpu::route`). The picks are then scattered into the
//! slots.
//!
//! **Capacity.** `P = ceil(t k / 32) + E` pages, fixed by the shapes and never by the data, so a
//! captured trace replays it with whatever ids it finds. The pages used are at most
//! `ceil(t k / 32) + E - ceil(E / 32)` (each nonempty expert wastes at most 31 slots), so the last
//! page is always unused: the slot of a pick not on the card. Used pages come first, in ascending
//! expert; every page past them names [`Unused`]'s block.

pub(crate) mod jobs;

use crate::index::Repeats;
use crate::session::{Session, RESET_BUDGET};
use crate::sfpu::ops::kind_sfpu;
use crate::sfpu::reduce::{Axis, ReduceOp};
use crate::sfpu::route::{MAX_EXPERTS, MAX_PICKS};
use crate::sfpu::scan::ScanOp;
use crate::tensor::{BlockOperand, DramTensor, Elem, Eltwise, Pad, TensorError, Work};
use tt_device::Transport;

type Result<T> = std::result::Result<T, TensorError>;

/// What an unused page names.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Unused {
    /// `E`: the card's zero block, which a halves layout keeps past its experts (two cards; a
    /// grouped product's weight then has `E + 1` blocks).
    ZeroBlock,
    /// `E`, past a weight of exactly `E` blocks (one card, no zero block): a block no page may
    /// read, so only for a grouped product that skips the pages naming it (its skip at `E`, the
    /// weight's blocks), which reads nothing of them, the table's last page included: on one card
    /// no pick is off the card, so nothing reads that page's rows either.
    Skipped,
}

/// The shapes of a route table, `P` its pages.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RouteShape {
    /// Tokens of the chunk.
    pub tokens: usize,
    /// Picks a token (top-k).
    pub k: usize,
    /// Experts on the card, `E`: local ids `0..E`, and `E` for a pick on another card.
    pub experts: usize,
    pub unused: Unused,
}

impl RouteShape {
    /// Pages: `ceil(t k / 32) + E`.
    pub fn pages(&self) -> usize {
        (self.tokens * self.k).div_ceil(32) + self.experts
    }

    /// An expert table's columns: the experts, in whole tiles.
    pub fn width(&self) -> usize {
        self.experts.next_multiple_of(32)
    }

    /// The slot of a pick not on the card: the last slot of the last page, always unused.
    pub fn sentinel(&self) -> usize {
        self.pages() * 32 - 1
    }

    fn check(&self) -> Result<()> {
        let picks = self.tokens.checked_mul(self.k);
        if self.tokens == 0
            || !(1..=MAX_PICKS).contains(&self.k)
            || !(1..=MAX_EXPERTS).contains(&self.experts)
            || picks.is_none_or(|n| n >= 1 << 24)
        {
            return Err(TensorError::Shape(format!(
                "a route table of {} tokens, {} picks a token and {} experts: at least a token, 1 to {MAX_PICKS} \
                 picks of it, 1 to {MAX_EXPERTS} experts",
                self.tokens, self.k, self.experts,
            )));
        }
        Ok(())
    }
}

/// The data-independent tensors a route table reads, for one [`RouteShape`]
/// ([`Session::route_plan`]): built once and read by every layer's table of a chunk of that shape.
/// They live as long as the traces that read them; free them with [`Session::free_route_plan`].
#[derive(Debug)]
pub struct RoutePlan {
    pub shape: RouteShape,
    /// I32 `[P, w]` (`w` [`RouteShape::width`]): `p` in every expert's column of row `p`, -1 in the columns past
    /// them, which no page's end is at or before.
    page_iota: DramTensor,
    /// I32 `[t k, 2]`: row `r` is `(r / k, r)`, a pick's token and its flat index.
    picks: DramTensor,
    /// I32 `[P 32, 2]`: row `s` is `(s mod t, t k)`, what an unused slot `s` holds. The tokens in
    /// turn, not one: most slots are unused, and naming one token reads that row's few places
    /// from one or two channels.
    empty: DramTensor,
    /// I32 `[1, 2]`: `(0, t k)`.
    empty_row: DramTensor,
}

impl RoutePlan {
    /// Its shape and tensors in a snapshot (`Session::take_snapshot`).
    #[doc(hidden)]
    pub fn write_to(&self, w: &mut crate::codec::Writer) {
        let s = self.shape;
        [s.tokens, s.k, s.experts].iter().for_each(|&n| w.len(n));
        w.flag(s.unused == Unused::Skipped);
        for t in self.tensors() {
            t.write_to(w);
        }
    }

    /// What [`RoutePlan::write_to`] wrote, on a chip of the channels `of`.
    #[doc(hidden)]
    pub fn read_from(
        r: &mut crate::codec::Reader<'_>,
        of: &crate::lease::Restored,
    ) -> Option<RoutePlan> {
        let shape = RouteShape {
            tokens: r.size()?,
            k: r.size()?,
            experts: r.size()?,
            unused: match r.flag()? {
                true => Unused::Skipped,
                false => Unused::ZeroBlock,
            },
        };
        let mut next = || DramTensor::read_from(r, of);
        Some(RoutePlan {
            shape,
            page_iota: next()?,
            picks: next()?,
            empty: next()?,
            empty_row: next()?,
        })
    }

    /// Its tensors, in a snapshot's order.
    #[doc(hidden)]
    pub fn tensors(&self) -> [&DramTensor; 4] {
        [&self.page_iota, &self.picks, &self.empty, &self.empty_row]
    }
}

/// A chunk's route table on one card, all I32 ([`Session::route_pages`]).
#[derive(Debug)]
pub struct RoutePages {
    /// `[P, 1]`: page `p`'s expert, a grouped product's `pid`. Pages are in ascending expert, an
    /// expert with `c` picks taking `ceil(c / 32)` consecutive pages; an unused page names
    /// [`Unused`]'s block.
    pub page_ids: DramTensor,
    /// `[1, P 32]`: slot `32 p + i`'s token, whose row of `x` it takes (a `[1, n]` index row, as
    /// `Session::select_rows` reads one); any token in an unused slot, and
    /// token 0 in the last ([`RouteShape::sentinel`]). Within a page, picks ascend in
    /// flat order `r = token k + j`.
    pub page_rows: DramTensor,
    /// `[1, P 32]`: slot `32 p + i`'s flat pick `r`, to gather its routing weight; `t k` in an
    /// unused slot (the caller's one zero weight past the picks).
    pub page_picks: DramTensor,
    /// `[t, k]`: each pick's slot `32 p + i`; a pick not on the card (id `E`) gets
    /// [`RouteShape::sentinel`], `32 P - 1`, a slot no pick takes.
    pub slot_of: DramTensor,
}

impl<T: Transport> Session<T> {
    /// The constants a route table of `shape` reads ([`RoutePlan`]): index metadata uploaded once,
    /// independent of the ids. An upload is allowed in a capture (it is the host's, not the
    /// replay's), so a plan may be made where its first table is.
    pub fn route_plan(&mut self, shape: RouteShape) -> Result<RoutePlan> {
        shape.check()?;
        let (t, k, e) = (shape.tokens, shape.k, shape.experts);
        let (w, p) = (shape.width(), shape.pages());
        let n = t * k;
        let page_iota: Vec<u32> = (0..p as u32)
            .flat_map(|r| (0..w).map(move |c| if c < e { r } else { u32::MAX }))
            .collect();
        let picks: Vec<u32> = (0..n).flat_map(|r| [(r / k) as u32, r as u32]).collect();
        let empty: Vec<u32> = (0..32 * p)
            .flat_map(|s| [(s % t) as u32, n as u32])
            .collect();
        let made = [
            self.upload_bits(&page_iota, p, w, Elem::I32)?,
            self.upload_bits(&picks, n, 2, Elem::I32)?,
            self.upload_bits(&empty, 32 * p, 2, Elem::I32)?,
            self.upload_bits(&[0, n as u32], 1, 2, Elem::I32)?,
        ];
        let mut it = made.into_iter();
        let mut next = || it.next().expect("four constants");
        Ok(RoutePlan {
            shape,
            page_iota: next(),
            picks: next(),
            empty: next(),
            empty_row: next(),
        })
    }

    /// Free a [`RoutePlan`]'s tensors.
    pub fn free_route_plan(&mut self, plan: RoutePlan) -> Result<()> {
        drop(plan);
        self.reclaim()
    }

    /// Free a [`RoutePages`]' tensors.
    pub fn free_route_pages(&mut self, pages: RoutePages) -> Result<()> {
        drop(pages);
        self.reclaim()
    }

    /// The route table of a chunk's picks `ids` (I32 `[t, k]` on the card, local ids: `0..E` this
    /// card's experts, `E` a pick on another card), as [`RoutePages`] describes it, by `plan`'s
    /// shape. Exact integer work on the card, whose job lists depend on the shapes alone: a trace
    /// replays it with the ids it finds.
    ///
    /// A token's ids on the card must be distinct (a top-k's are): a token's two picks of one
    /// expert would share a slot. Any id past the experts is taken as `E`.
    pub fn route_pages(&mut self, ids: &DramTensor, plan: &RoutePlan) -> Result<RoutePages> {
        let shape = plan.shape;
        ids.expect("a route table's ids", Elem::I32)?;
        if [ids.rows, ids.cols] != [shape.tokens, shape.k] {
            return Err(TensorError::Shape(format!(
                "route table ids [{}, {}] for a plan of [{}, {}]",
                ids.rows, ids.cols, shape.tokens, shape.k
            )));
        }
        let (k, p) = (shape.k, shape.pages());
        let n = shape.tokens * k;
        // `[tile rows, w]`: what each tile row of tokens picks of each expert, then with the rows above it.
        let work = jobs::counts(self.dram_alloc()?, ids, shape)?;
        let counts = self.route_kernel(work)?;
        let picked = self.scan(&counts, ScanOp::ISum)?;
        let (starts, jobs, desc) = jobs::starts(self.dram_alloc()?, &picked, shape)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        starts.ends.set_pad(Pad::Undefined);
        let work = jobs::slots(self.dram_alloc()?, ids, &starts.first, &picked, shape)?;
        let slot_of = self.route_kernel(work)?;
        // A page's expert: how many experts' pages end at or before it. An unused page counts them all.
        let at_or_past = Eltwise {
            kind: kind_sfpu::INT_GE,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let past = self.eltwise(at_or_past, &plan.page_iota, Some(&starts.ends))?;
        let page_ids = self.reduce(&past.retyped(Elem::I32)?, ReduceOp::SumI32, Axis::Cols)?;
        // The picks scattered into their slots, `(token, r)` a slot; the sentinel's slot (the
        // last, always unused) restored after. Every other slot is one pick's, so the units may
        // share the picks: only the sentinel repeats, and the restore waits for them all.
        let flat: Vec<[usize; 2]> = (0..n).map(|r| [r / k, r % k]).collect();
        let flat = self.repack(&slot_of, &flat, [1, n])?;
        let table = self.copy(&plan.empty)?;
        let picks = BlockOperand::whole(&plan.picks);
        self.scatter_rows_with(&table, &flat, picks, false, Repeats::Unordered)?;
        self.write_rows(&table, &plan.empty_row, &[(32 * p - 1, 0)])?;
        // Each column as a `[1, P 32]` index row.
        let mut column = |c: usize| {
            let sources: Vec<[usize; 2]> = (0..32 * p).map(|s| [s, c]).collect();
            self.repack(&table, &sources, [1, 32 * p])
        };
        Ok(RoutePages {
            slot_of,
            page_ids,
            page_rows: column(0)?,
            page_picks: column(1)?,
        })
    }

    /// One of the table's own kernels queued, a unit a job where there are enough.
    fn route_kernel(&mut self, work: Work) -> Result<DramTensor> {
        let Work { out, jobs, desc } = work;
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        out.set_pad(Pad::Undefined);
        Ok(out)
    }
}
