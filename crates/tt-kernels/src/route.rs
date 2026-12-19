//! The route table of a grouped mixture-of-experts product (slice 9, S9.1;
//! `docs/plans/inkling-codesign-loop/slice-9-grouped-experts.md`): a prompt chunk's picks,
//! counting-sorted by expert into **pages** of up to 32 picks, every page one expert's, on the
//! card and with no host read. [`Session::matmul_grouped`] then multiplies page `p` (a tile row of
//! the rows [`RoutePages::page_rows`] gathers) by the expert block [`RoutePages::page_ids`] names.
//!
//! Integer work, exact and deterministic: no numeric contract applies. Composed of existing ops
//! (no kernel of its own): a one-hot of the picks against the card's experts, a cumulative sum
//! down the tokens (each pick's rank within its expert), each expert's page count and first page,
//! a pick of each token's slots, and a scatter of the picks into the slots.
//!
//! **Capacity.** `P = ceil(t k / 32) + E` pages, fixed by the shapes and never by the data, so a
//! captured trace replays it with whatever ids it finds. The pages used are at most
//! `ceil(t k / 32) + E - ceil(E / 32)` (each nonempty expert wastes at most 31 slots), so the last
//! page is always unused: the slot of a pick not on the card. Used pages come first, in ascending
//! expert; every page past them names [`Unused`]'s block.
//!
//! **Pages of several tile rows** ([`RouteShape::page_tiles`] `G`, `docs/plans/operand-reuse.md`
//! R2): a page is `32 G` slots of one expert, an expert with `c` picks taking `ceil(c / 32 G)`
//! pages, so a grouped product reads its expert's block once for up to `32 G` picks. `P = ceil(t k
//! / 32 G) + E` pages of `32 G` slots, the last again always unused.

use crate::session::Session;
use crate::sfpu::ops::kind_sfpu;
use crate::sfpu::reduce::{Axis, ReduceOp};
use crate::sfpu::scan::ScanOp;
use crate::tensor::{BlockOperand, DramTensor, Elem, Eltwise, TensorError};
use tt_device::Transport;

type Result<T> = std::result::Result<T, TensorError>;

/// The integer `v` as an immediate: its raw bits (`kind_sfpu`'s `INT_*` scalars).
fn int(v: i64) -> f32 {
    f32::from_bits(v as i32 as u32)
}

fn op(kind: u32, scalar: f32) -> Eltwise {
    Eltwise {
        kind,
        scalar,
        scalar2: 0.0,
    }
}

/// What an unused page names.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Unused {
    /// `E`: the card's zero block, which a halves layout keeps past its experts (two cards; a
    /// grouped product's weight then has `E + 1` blocks).
    ZeroBlock,
    /// `E - 1`, the last expert: a valid block of a weight of exactly `E` blocks (one card). Its
    /// rows are never read back.
    LastExpert,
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
    /// Tile rows a page, `G`: 1, 2, 4 or 8 (`tensor::GroupedPages::tiles`).
    pub page_tiles: usize,
}

impl RouteShape {
    /// Pages: `ceil(t k / 32 G) + E`.
    pub fn pages(&self) -> usize {
        (self.tokens * self.k).div_ceil(32 * self.page_tiles.max(1)) + self.experts
    }

    /// Slots: `32 G` a page.
    pub fn slots(&self) -> usize {
        32 * self.page_tiles * self.pages()
    }

    /// The one-hot's columns: the experts and the sentinel `E`, whole tiles.
    pub fn width(&self) -> usize {
        (self.experts + 1).div_ceil(32) * 32
    }

    /// The slot of a pick not on the card: the last slot of the last page, always unused.
    pub fn sentinel(&self) -> usize {
        self.slots() - 1
    }

    fn check(&self) -> Result<()> {
        let picks = self.tokens.checked_mul(self.k);
        if self.tokens == 0
            || !(1..=crate::index::PICK_MANY_MAX).contains(&self.k)
            || self.experts == 0
            || !self.page_tiles.is_power_of_two()
            || self.page_tiles > crate::tensor::GROUPED_PAGE_TILES_MAX
            || picks.is_none_or(|n| n >= 1 << 24)
            || !crate::index::picks_fit(self.tokens, self.width(), self.k)
        {
            return Err(TensorError::Shape(format!(
                "a route table of {} tokens, {} picks a token and {} experts in pages of {} tile \
                 rows: tokens and experts at least 1, 1 to {} picks a token, a token's picks \
                 fitting one batch, pages of a power of two up to {} tile rows",
                self.tokens,
                self.k,
                self.experts,
                self.page_tiles,
                crate::index::PICK_MANY_MAX,
                crate::tensor::GROUPED_PAGE_TILES_MAX,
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
    /// F32 `[t, k w]`: in every row, block `j`'s column `e` holds `e` for an expert, `-1` for the
    /// sentinel's and the padding experts' columns (`w` [`RouteShape::width`]), so the one-hot
    /// counts a token's picks of each expert on the card and nothing else.
    iota: DramTensor,
    /// Bool `[1, w]`: the columns at or past `E`, whose slot is the sentinel.
    sentinel: DramTensor,
    /// Bool `[1, w]`: the columns whose first page does **not** end an expert an unused page
    /// counts past (all but `1..=E`, or `1..E` for [`Unused::LastExpert`]).
    uncounted: DramTensor,
    /// I32 `[P, w]`: `p G` (page `p`'s first tile row) in every column of row `p`.
    page_iota: DramTensor,
    /// I32 `[t k, 2]`: row `r` is `(r / k, r)`, a pick's token and its flat index.
    picks: DramTensor,
    /// I32 `[32 G P, 2]`: every row `(0, t k)`, what an unused slot holds.
    empty: DramTensor,
    /// I32 `[1, 2]`: `(0, t k)`.
    empty_row: DramTensor,
}

impl RoutePlan {
    fn tensors(self) -> [DramTensor; 7] {
        [
            self.iota,
            self.sentinel,
            self.uncounted,
            self.page_iota,
            self.picks,
            self.empty,
            self.empty_row,
        ]
    }
}

/// A chunk's route table on one card, all I32 ([`Session::route_pages`]).
#[derive(Debug)]
pub struct RoutePages {
    /// `[P, 1]`: page `p`'s expert, a grouped product's `pid`. Pages are in ascending expert, an
    /// expert with `c` picks taking `ceil(c / 32 G)` consecutive pages; an unused page names
    /// [`Unused`]'s block. Used pages come first.
    pub page_ids: DramTensor,
    /// `[1, 32 G P]`: slot `32 G p + i`'s token, whose row of `x` it takes (a `[1, n]` index row,
    /// as `Session::select_rows` reads one); `0` in an unused slot. Within a page, picks ascend in
    /// flat order `r = token k + j`.
    pub page_rows: DramTensor,
    /// `[1, 32 G P]`: slot `32 G p + i`'s flat pick `r`, to gather its routing weight; `t k` in
    /// an unused slot (the caller's one zero weight past the picks).
    pub page_picks: DramTensor,
    /// `[t, k]`: each pick's slot `32 G p + i`; a pick not on the card (id `E`) gets
    /// [`RouteShape::sentinel`], `32 G P - 1`, a slot no pick takes.
    pub slot_of: DramTensor,
}

/// Columns `col..col + cols` of `x`'s `t` rows.
fn block(x: &DramTensor, col: usize, cols: usize) -> BlockOperand<'_> {
    BlockOperand {
        tensor: x,
        at: [0, col],
        dims: [x.rows, cols],
    }
}

impl<T: Transport> Session<T> {
    /// The constants a route table of `shape` reads ([`RoutePlan`]): index metadata uploaded once,
    /// independent of the ids. An upload is allowed in a capture (it is the host's, not the
    /// replay's), so a plan may be made where its first table is.
    pub fn route_plan(&mut self, shape: RouteShape) -> Result<RoutePlan> {
        shape.check()?;
        let (t, k, e, w, p, slots) = (
            shape.tokens,
            shape.k,
            shape.experts,
            shape.width(),
            shape.pages(),
            shape.slots(),
        );
        let g = shape.page_tiles;
        let n = t * k;
        let iota_row: Vec<f32> = (0..k * w)
            .map(|c| match c % w {
                x if x < e => x as f32,
                _ => -1.0,
            })
            .collect();
        let iota: Vec<f32> = (0..t).flat_map(|_| iota_row.iter().copied()).collect();
        let counted = |c: usize| match shape.unused {
            Unused::ZeroBlock => (1..=e).contains(&c),
            Unused::LastExpert => (1..e).contains(&c),
        };
        let sentinel: Vec<u32> = (0..w).map(|c| u32::from(c >= e)).collect();
        let uncounted: Vec<u32> = (0..w).map(|c| u32::from(!counted(c))).collect();
        let page_iota: Vec<u32> = (0..p)
            .flat_map(|r| (0..w).map(move |_| (r * g) as u32))
            .collect();
        let picks: Vec<u32> = (0..n).flat_map(|r| [(r / k) as u32, r as u32]).collect();
        let empty: Vec<u32> = (0..slots).flat_map(|_| [0, n as u32]).collect();
        let mut made: Vec<DramTensor> = Vec::new();
        let result = (|| {
            made.push(self.upload(&iota, t, k * w)?);
            made.push(self.upload_bits(&sentinel, 1, w, Elem::Bool)?);
            made.push(self.upload_bits(&uncounted, 1, w, Elem::Bool)?);
            made.push(self.upload_bits(&page_iota, p, w, Elem::I32)?);
            made.push(self.upload_bits(&picks, n, 2, Elem::I32)?);
            made.push(self.upload_bits(&empty, slots, 2, Elem::I32)?);
            made.push(self.upload_bits(&[0, n as u32], 1, 2, Elem::I32)?);
            Ok::<_, TensorError>(())
        })();
        if let Err(error) = result {
            for t in made {
                self.free(t)?;
            }
            return Err(error);
        }
        let mut it = made.into_iter();
        let mut next = || it.next().expect("seven constants");
        Ok(RoutePlan {
            shape,
            iota: next(),
            sentinel: next(),
            uncounted: next(),
            page_iota: next(),
            picks: next(),
            empty: next(),
            empty_row: next(),
        })
    }

    /// Free a [`RoutePlan`]'s tensors.
    pub fn free_route_plan(&mut self, plan: RoutePlan) -> Result<()> {
        for t in plan.tensors() {
            self.free(t)?;
        }
        Ok(())
    }

    /// Free a [`RoutePages`]' tensors.
    pub fn free_route_pages(&mut self, pages: RoutePages) -> Result<()> {
        for t in [
            pages.page_ids,
            pages.page_rows,
            pages.page_picks,
            pages.slot_of,
        ] {
            self.free(t)?;
        }
        Ok(())
    }

    /// The route table of a chunk's picks `ids` (I32 `[t, k]` on the card, local ids: `0..E` this
    /// card's experts, `E` a pick on another card), as [`RoutePages`] describes it, by `plan`'s
    /// shape. Exact integer work on the card, about 27 ops whose job lists depend on the shapes
    /// alone: a trace replays it with the ids it finds.
    ///
    /// A token's ids on the card must be distinct (a top-k's are): a token's two picks of one
    /// expert would share a slot. An id in `E..w` (`w` [`RouteShape::width`]) is taken as `E`; one
    /// past it stops the mover's pick with `DOMAIN`.
    pub fn route_pages(&mut self, ids: &DramTensor, plan: &RoutePlan) -> Result<RoutePages> {
        let shape = plan.shape;
        ids.expect("a route table's ids", Elem::I32)?;
        if [ids.rows, ids.cols] != [shape.tokens, shape.k] {
            return Err(TensorError::Shape(format!(
                "route table ids [{}, {}] for a plan of [{}, {}]",
                ids.rows, ids.cols, shape.tokens, shape.k
            )));
        }
        let mut tmp: Vec<DramTensor> = Vec::new();
        let mut outs: Vec<DramTensor> = Vec::new();
        let result = self.route_pages_into(ids, plan, &mut tmp, &mut outs);
        for t in tmp {
            self.free(t)?;
        }
        if let Err(error) = result {
            for t in outs {
                self.free(t)?;
            }
            return Err(error);
        }
        let mut it = outs.into_iter();
        let mut next = || it.next().expect("four outputs");
        Ok(RoutePages {
            slot_of: next(),
            page_ids: next(),
            page_rows: next(),
            page_picks: next(),
        })
    }

    /// [`Session::route_pages`]' ops: every intermediate pushed to `tmp` (freed by the caller,
    /// whatever happens) and each output to `outs` in the order `slot_of`, `page_ids`,
    /// `page_rows`, `page_picks`.
    fn route_pages_into(
        &mut self,
        ids: &DramTensor,
        plan: &RoutePlan,
        tmp: &mut Vec<DramTensor>,
        outs: &mut Vec<DramTensor>,
    ) -> Result<()> {
        let shape = plan.shape;
        let (t, k, w, n_slots) = (shape.tokens, shape.k, shape.width(), shape.slots());
        let n = t * k;
        // `G` tile rows a page: `32 G = 1 << shift` slots.
        let g = shape.page_tiles;
        let shift = 5 + g.trailing_zeros() as i64;
        // The one-hot of each token's picks, a block a pick: `[t, k w]`, column `j w + e` true
        // where pick `j` is expert `e` (`e < E`; the plan's -1 never matches).
        let ids_f = self.eltwise(op(kind_sfpu::I32_TO_F32, 0.0), ids, None)?;
        tmp.push(ids_f.clone());
        let spread = self.spread_cols(&ids_f)?;
        tmp.push(spread.clone());
        let one_hot = self.eltwise3_spread(
            op(kind_sfpu::EQ, 0.0),
            &plan.iota,
            Some(&spread),
            None,
            [w / 32, 0],
        )?;
        tmp.push(one_hot.clone());
        // Its blocks summed, halves at a time: `counts[t, e]`, the token's picks of expert `e`
        // (0 or 1 for distinct ids). An odd count's last block is added at the end.
        let mut cur = one_hot.retyped(Elem::I32)?;
        let mut blocks = k;
        let mut left: Vec<(DramTensor, usize)> = Vec::new();
        while blocks > 1 {
            let h = blocks / 2;
            let sum = self.eltwise_blocks(
                op(kind_sfpu::INT_ADD, 0.0),
                block(&cur, 0, h * w),
                Some(block(&cur, h * w, h * w)),
                None,
            )?;
            tmp.push(sum.clone());
            if blocks % 2 == 1 {
                left.push((cur.clone(), 2 * h * w));
            }
            cur = sum;
            blocks = h;
        }
        for (x, col) in left {
            let sum = self.eltwise_blocks(
                op(kind_sfpu::INT_ADD, 0.0),
                block(&cur, 0, w),
                Some(block(&x, col, w)),
                None,
            )?;
            tmp.push(sum.clone());
            cur = sum;
        }
        let counts = cur;
        // Each pick's rank within its expert, plus one: the inclusive sum down the tokens.
        let ranks = self.scan(&counts, ScanOp::ISum)?;
        tmp.push(ranks.clone());
        // Each expert's picks, then pages: `ceil(c / 32 G)`, counted in tile rows (`G` a page).
        let total = self.reduce(&counts, ReduceOp::SumI32, Axis::Rows)?;
        tmp.push(total.clone());
        let plus = self.eltwise(
            op(kind_sfpu::INT_ADD_S, int((1 << shift) - 1)),
            &total,
            None,
        )?;
        tmp.push(plus.clone());
        let mut pages = self.eltwise(op(kind_sfpu::INT_SHR_S, int(shift)), &plus, None)?;
        tmp.push(pages.clone());
        if g > 1 {
            pages = self.eltwise(
                op(kind_sfpu::INT_SHL_S, int(g.trailing_zeros() as i64)),
                &pages,
                None,
            )?;
            tmp.push(pages.clone());
        }
        // Each expert's first page: the exclusive sum of the pages, along the row. The row as a
        // column shifted down by one (its first datum the last column's, an empty one: `w > E`),
        // summed down, and laid back as a row.
        let shifted: Vec<[usize; 2]> = (0..w).map(|c| [0, (c + w - 1) % w]).collect();
        let column = self.repack(&pages, &shifted, [w, 1])?;
        tmp.push(column.clone());
        let starts_col = self.scan(&column, ScanOp::ISum)?;
        tmp.push(starts_col.clone());
        let back: Vec<[usize; 2]> = (0..w).map(|c| [c, 0]).collect();
        let starts = self.repack(&starts_col, &back, [1, w])?;
        tmp.push(starts.clone());
        // A pick's slot: `32 start[e] + rank - 1`, or the sentinel off the card.
        let first = self.eltwise(op(kind_sfpu::INT_SHL_S, int(5)), &starts, None)?;
        tmp.push(first.clone());
        let less = self.eltwise(op(kind_sfpu::INT_SUB_S, int(1)), &first, None)?;
        tmp.push(less.clone());
        let offset = self.eltwise(
            op(kind_sfpu::INT_MASK_FILL, int(shape.sentinel() as i64)),
            &less,
            Some(&plan.sentinel),
        )?;
        tmp.push(offset.clone());
        let slots = self.eltwise(op(kind_sfpu::INT_ADD, 0.0), &ranks, Some(&offset))?;
        tmp.push(slots.clone());
        let slot_of = self.pick_columns(&slots, ids)?;
        outs.push(slot_of.clone());
        // A page's expert: how many experts' pages end at or before its first tile row (expert
        // `e`'s end is expert `e + 1`'s first), up to `E`; an unused page counts them all.
        let ends = self.eltwise(
            op(kind_sfpu::INT_MASK_FILL, int(i32::MAX as i64)),
            &starts,
            Some(&plan.uncounted),
        )?;
        tmp.push(ends.clone());
        let past = self.eltwise(op(kind_sfpu::INT_GE, 0.0), &plan.page_iota, Some(&ends))?;
        tmp.push(past.clone());
        let page_ids = self.reduce(&past.retyped(Elem::I32)?, ReduceOp::SumI32, Axis::Cols)?;
        outs.push(page_ids);
        // The picks scattered into their slots, `(token, r)` a slot; the sentinel's slot (the
        // last, always unused) restored after.
        let flat: Vec<[usize; 2]> = (0..n).map(|r| [r / k, r % k]).collect();
        let flat = self.repack(&slot_of, &flat, [1, n])?;
        tmp.push(flat.clone());
        let table = self.copy(&plan.empty)?;
        tmp.push(table.clone());
        self.scatter_rows_into(&table, &flat, &plan.picks, false)?;
        self.write_rows(&table, &plan.empty_row, &[(n_slots - 1, 0)])?;
        // Each column as a `[1, 32 G P]` index row.
        for c in 0..2 {
            let sources: Vec<[usize; 2]> = (0..n_slots).map(|s| [s, c]).collect();
            let row = self.repack(&table, &sources, [1, n_slots])?;
            outs.push(row);
        }
        Ok(())
    }
}
