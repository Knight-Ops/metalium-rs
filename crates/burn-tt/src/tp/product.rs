//! Products with a split weight: by its columns, and by its rows (the Megatron layout).
//!
//! A comment here that names the module docs means [`super`]'s.

use tt_device::Transport;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::Session;
use tt_kernels::tensor::Operand;
use tt_kernels::tensor::{DramTensor, Elem, Layout};

use super::layout::{deal, merged};
use super::probes::{HALVES_SWAPPED, K_HALF_OFF, ONE_TILE_OFF, WHOLE};
use super::run::{experts_refused, local_refused, row_parts_refused};
use super::{HalvesSum, Placed, Ranges, RowParts, TpEngine, TRANSPOSED_SPLIT_MIN};
use crate::error::TtError;
use crate::server::engine::BufferOps;
use crate::server::{BufferId, MatmulArg};
use tt_kernels::trace::op_name;

/// A product with a row-parallel weight ([`TpEngine::row_product`]): `[m, k] @ [k, n]`.
struct RowProduct {
    /// Each card's `A`, and the first of its columns that the card's half of `B` meets.
    a: [BufferId; 2],
    k0: [usize; 2],
    /// Each card's `K` half of `B`.
    b: [BufferId; 2],
    /// `m`, `k` and `n`.
    dims: [usize; 3],
    fidelity: Fidelity,
    out: Elem,
}

/// The first column of each term of a halves' sum, `np` columns a half: card 0's half first.
fn halves_at(np: usize) -> [usize; 2] {
    match HALVES_SWAPPED.on() {
        true => [np, 0],
        false => [0, np],
    }
}

/// Each card's part of a product's `B`, and the columns of the whole that it makes.
type Dealt = [Option<(DramTensor, Ranges)>; 2];

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// `A @ B` over a row-parallel `B` (the Megatron layout): each card its `K` half,
    /// `A`'s columns `k[c]` times its rows of `B`, into its block of an F32 partials tensor
    /// (`[m, 2 np]`, card 0's at column 0, card 1's at `np`); one exchange of the partials (each
    /// card's block into the same block on the other); then on both cards the halves added, card
    /// 0's first, rounded once at the pack to `out` (`Session::halves_sum_as`): replicated, the same
    /// bits on both cards, and one card's `TT_ROW_PARALLEL=halves` product bit for bit.
    fn row_product(
        &mut self,
        a: BufferId,
        b: &RowParts,
        fidelity: Fidelity,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let a = self.a_by_halves(a, b)?;
        let ta = self.bufs[0].operand(a[0])?;
        let (m, k, n) = (ta.rows, ta.cols, b.cols);
        if k != b.rows {
            return Err(TtError::Device(format!(
                "tensor parallelism: a product of [{m}, {k}] by [{}, {n}]",
                b.rows
            )));
        }
        if !(1..=32).contains(&m) {
            return Err(row_parts_refused(b, &format!("a product of {m} rows")));
        }
        // The negative control: card 1's half of `A` one tile column early.
        let early = if K_HALF_OFF.on() { 32 } else { 0 };
        let p = RowProduct {
            a,
            k0: [b.k[0].0, b.k[1].0 - early],
            b: b.ids,
            dims: [m, k, n],
            fidelity,
            out,
        };
        match tt_kernels::tensor::dense_slots(m, n) {
            Some(_) => self.row_product_dense(&p),
            None => self.row_product_tiles(&p),
        }
    }

    /// The `A` of a product with the row-parallel `b`: held split by `b`'s `K` halves (the context
    /// by head, `silu * up`) it is read where it lies, no gather; any other is gathered first and
    /// each card reads its columns of the whole: the same halves either way.
    fn a_by_halves(&mut self, a: BufferId, b: &RowParts) -> Result<[BufferId; 2], TtError> {
        if let Some(Placed::Pending(p)) = self.placed.get(&a) {
            if (0..2).all(|c| merged(p.cols[c].clone()) == [b.k[c]]) {
                return Ok(p.ids);
            }
        }
        self.gather_for(a, "a row-parallel product's A")?;
        match self.placed.get(&a) {
            Some(Placed::Rep(ids)) => Ok(*ids),
            _ => Err(TtError::unsupported(
                "tensor parallelism: a row-parallel product's `A` neither replicated nor split by \
                 its `K` halves",
            )),
        }
    }

    /// A row-parallel product of more than 16 rows (a prompt chunk's): the partials crossed as
    /// whole tiles, the destination their row form, and summed at once.
    fn row_product_tiles(&mut self, p: &RowProduct) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, budget) = (self.route, self.budget);
        let [m, k, n] = p.dims;
        let np = n.div_ceil(32) * 32;
        let made = op_name(&format!("row-parallel product {m}x{k}x{n}'s partials"));
        let (id, whole) = self.destination(m, 2 * np, Elem::F32)?;
        let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
            for c in 0..2 {
                let a = self.bufs[c].operand(p.a[c])?;
                let half = self.bufs[c].operand(p.b[c])?;
                let into = whole[c].run_view(c * np, m, n)?;
                self.mesh.card(c).matmul_dram_half_into(
                    &a,
                    p.k0[c],
                    &half,
                    (route, p.fidelity),
                    budget,
                    &into,
                )?;
            }
            self.hold_split(id, [vec![(0, np)], vec![(np, np)]], made)?;
            self.gather_for(id, "the halves' sum")?;
            let sums = self.each("the halves' sum", |bf, s, mp| {
                let t = bf.operand(mp.id(id)?)?;
                let sum = s.halves_sum_as(&t, halves_at(np), n, p.out)?;
                Ok(bf.insert_any(sum))
            })?;
            self.rep(sums)
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        self.free(id);
        result
    }

    /// A row-parallel product of at most 16 rows (a decode row's), its partials crossed dense
    /// ([`TpEngine::cross_dense`]): the same values as whole tiles, so the same bits.
    fn row_product_dense(&mut self, p: &RowProduct) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, budget) = (self.route, self.budget);
        let [m, k, n] = p.dims;
        let made = op_name(&format!(
            "row-parallel product {m}x{k}x{n}'s dense partials"
        ));
        // The product, then its rows packed by the units that wrote them (in a trace no barrier
        // between, so the product in effect writes them dense).
        let halves = self.cross_dense([m, n], made, |e, c, own, sent| {
            let a = e.bufs[c].operand(p.a[c])?;
            let half = e.bufs[c].operand(p.b[c])?;
            e.mesh.card(c).matmul_dram_half_dense(
                &a,
                p.k0[c],
                &half,
                (route, p.fidelity),
                budget,
                [own, sent],
            )?;
            Ok(())
        })?;
        self.hold_halves(halves, [m, n], p.out)
    }

    /// Both cards' `[m, n]` F32 partials, at most 16 rows, on each of them: a row-form tensor
    /// `[m, 2 np]` a card, card 0's partial at column 0 and card 1's at `np`. `partial` makes card
    /// `c`'s into the block of that tensor it is given (nothing crosses into it), and the same rows
    /// packed dense into the second (`Session::rows_to_dense`: a `[1, 2048]` FP32 partial's 8 KiB in
    /// 2 slots, not 256 KiB of whole tiles), its block of a reserve destination (`[1, 64 t]`: card
    /// 0's at slot 0, card 1's at `t`); the other card's is received there and put back in its rows
    /// (`Session::rows_from_dense`).
    pub(super) fn cross_dense(
        &mut self,
        dims: [usize; 2],
        made: &'static str,
        partial: impl FnMut(&mut Self, usize, &DramTensor, &DramTensor) -> Result<(), TtError>,
    ) -> Result<[DramTensor; 2], TtError> {
        let [m, n] = dims;
        let Some(slots) = tt_kernels::tensor::dense_slots(m, n) else {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: {made} of {m} rows (at most 16: a decode row's)"
            )));
        };
        let cols = 2 * n.div_ceil(32) * 32;
        let first = self.mesh.card(0).empty(m, cols, Elem::F32)?;
        let second = match self.mesh.card(1).empty(m, cols, Elem::F32) {
            Ok(second) => second,
            Err(e) => {
                let _ = self.mesh.card(0).free(first);
                return Err(e.into());
            }
        };
        let halves = [first, second];
        match self.cross_dense_into(&halves, dims, slots, made, partial) {
            Ok(()) => Ok(halves),
            Err(e) => {
                for (c, half) in halves.into_iter().enumerate() {
                    let _ = self.mesh.card(c).free(half);
                }
                Err(e)
            }
        }
    }

    fn cross_dense_into(
        &mut self,
        halves: &[DramTensor; 2],
        [m, n]: [usize; 2],
        slots: usize,
        made: &'static str,
        mut partial: impl FnMut(&mut Self, usize, &DramTensor, &DramTensor) -> Result<(), TtError>,
    ) -> Result<(), TtError> {
        let (np, w) = (n.div_ceil(32) * 32, 32 * slots);
        let (id, whole) = self.destination(1, 2 * w, Elem::F32)?;
        let crossed = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let own = halves[c].run_view(c * np, m, n)?;
                let sent = whole[c].cols_view(c * w, w)?;
                partial(self, c, &own, &sent)?;
            }
            self.hold_split(id, [vec![(0, w)], vec![(w, w)]], made)?;
            self.gather_for(id, "the halves' sum")?;
            for c in 0..2 {
                let other = 1 - c;
                let got = whole[c].cols_view(other * w, w)?;
                let into = halves[c].run_view(other * np, m, n)?;
                self.mesh.card(c).rows_from_dense(&got, &into)?;
            }
            Ok(())
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        self.free(id);
        crossed
    }

    /// The sum of `halves` ([`TpEngine::cross_dense`]) held, not made: the next add takes the
    /// partials as they lie (`ADD_ADD`); any other reader makes it first
    /// ([`TpEngine::gather_for`]). Where the sum is not F32 or `n` not whole tiles (no whole-tile
    /// blocks to add), made now.
    pub(super) fn hold_halves(
        &mut self,
        halves: [DramTensor; 2],
        [m, n]: [usize; 2],
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let mut ids = [BufferId::NONE; 2];
        for (c, half) in halves.into_iter().enumerate() {
            ids[c] = self.bufs[c].insert(half).0;
        }
        let id = self.name(Placed::Halves(HalvesSum {
            ids,
            m,
            n,
            at: halves_at(n.div_ceil(32) * 32),
            out,
        }));
        if out != Elem::F32 || n % 32 != 0 {
            if let Err(e) = self.gather_for(id, "") {
                self.free(id);
                return Err(e);
            }
        }
        Ok((id, [m, n]))
    }

    /// `B`'s columns ([`Self::product`]) and each card's part of it, one tensor of its parts side by side with the
    /// whole's columns that its product's columns go to, in order: one product a card. `None` where both cards
    /// compute the whole. `m`: the product's rows.
    fn dealt(&self, b: BufferId, tb: bool, m: usize) -> Result<Option<(usize, Dealt)>, TtError> {
        let mut dealt: Dealt = Default::default();
        let n;
        match self.placed.get(&b).cloned() {
            Some(Placed::Parts(p)) => {
                if tb {
                    return Err(TtError::unsupported(
                        "tensor parallelism: a split weight read transposed",
                    ));
                }
                if m > 32 {
                    return Err(TtError::unsupported(format!(
                        "tensor parallelism: a split weight's product of {m} rows (at most 32: a \
                         decode row or a chunk's)"
                    )));
                }
                n = p.cols;
                for c in 0..2 {
                    if let Some(first) = p.cards[c].first() {
                        let runs = match ONE_TILE_OFF.on() {
                            // The negative control: a card's second part one tile column on.
                            true => p.cards[c]
                                .iter()
                                .enumerate()
                                .map(|(i, x)| (x.col0 + 32 * usize::from(i == 1), x.cols))
                                .collect(),
                            false => p.cards[c].iter().map(|x| (x.col0, x.cols)).collect(),
                        };
                        dealt[c] = Some((self.bufs[c].operand(first.id)?, runs));
                    }
                }
            }
            Some(Placed::Rep(b_ids)) => {
                let tb0 = self.bufs[0].operand(b_ids[0])?;
                let rows_b = tb0.rows;
                let wide = tb && rows_b >= TRANSPOSED_SPLIT_MIN && !WHOLE.on();
                if !(wide && m <= 32 && tb0.placement.layout() == Layout::Interleaved) {
                    return Ok(None);
                }
                // The transposed table's rows are the product's columns: each card's rows as a
                // view, no weight moved.
                n = rows_b;
                for c in 0..2 {
                    let whole = self.bufs[c].operand(b_ids[c])?;
                    if let Some(&(r0, w)) = deal(&[rows_b], c).first() {
                        let view = whole.rows_view(r0, w).map_err(TtError::from)?;
                        dealt[c] = Some((view, vec![(r0, w)]));
                    }
                }
            }
            Some(Placed::Pending(_)) => unreachable!("gathered above"),
            Some(Placed::RowParts(_)) => unreachable!("a row-parallel product above"),
            Some(Placed::Halves(_)) => unreachable!("summed above"),
            Some(Placed::Experts(x)) => return Err(experts_refused(&x, "a product")),
            Some(Placed::Local(l)) => return Err(local_refused(&l, "a product's B")),
            Some(Placed::Rows(_)) => {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: buffer {b} holds each card's rows of attention by head, \
                     not a product's `B`"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {b}"))),
        }
        Ok(Some((n, dealt)))
    }

    /// `op(A) @ op(B)` with a result of `out`: split over the cards where `B` is (module docs),
    /// else on both cards whole.
    pub(super) fn product(
        &mut self,
        MatmulArg {
            id: a,
            transposed: ta,
        }: MatmulArg,
        MatmulArg {
            id: b,
            transposed: tb,
        }: MatmulArg,
        fidelity: Fidelity,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(Placed::RowParts(r)) = self.placed.get(&b).cloned() {
            return match ta || tb {
                true => Err(row_parts_refused(&r, "a transposed product")),
                false => self.row_product(a, &r, fidelity, out),
            };
        }
        if let Some(Placed::RowParts(r)) = self.placed.get(&a) {
            return Err(row_parts_refused(r, "a product's `A`"));
        }
        match self.placed.get(&a) {
            Some(Placed::Local(l)) => return Err(local_refused(l, "a product's `A`")),
            Some(Placed::Experts(x)) => return Err(experts_refused(x, "a product's `A`")),
            _ => {}
        }
        let (route, budget) = (self.route, self.budget);
        let a_ids = self
            .gather_for(a, "a product's A")
            .and_then(|()| self.rep_ids(a))
            .map_err(|_| {
                TtError::unsupported(
                    "tensor parallelism: a product's `A` split over the cards (only `B` is dealt)",
                )
            })?;
        let ta0 = self.bufs[0].operand(a_ids[0])?;
        let m = if ta { ta0.cols } else { ta0.rows };
        self.gather_for(b, "a product's B")?;
        let Some((n, dealt)) = self.dealt(b, tb, m)? else {
            let r = self.each("float_matmul", |bf, s, mp| {
                let a = MatmulArg {
                    id: mp.id(a)?,
                    transposed: ta,
                };
                let b = MatmulArg {
                    id: mp.id(b)?,
                    transposed: tb,
                };
                bf.matmul_as(s, a, b, (route, fidelity).into(), budget, out.into())
            })?;
            return self.rep(r);
        };
        let k = if ta { ta0.rows } else { ta0.cols };
        let made = op_name(&format!("product {m}x{k}x{n}"));
        let (id, whole) = self.destination(m, n, out)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let a_c = self.bufs[c].operand(a_ids[c])?;
                let Some((bt, runs)) = &dealt[c] else {
                    continue;
                };
                let route = match (a_c.elem, bt.elem) {
                    (Elem::Packed(_), _) | (_, Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
                    _ => route,
                };
                self.mesh
                    .card(c)
                    .matmul_dram_into_runs(
                        Operand::new(&a_c, ta),
                        Operand::new(bt, tb),
                        (route, fidelity),
                        budget,
                        &whole[c],
                        runs,
                    )
                    .map_err(TtError::from)?;
            }
            // Held split: gathered when an op reads it whole.
            let cols = [0, 1].map(|c| dealt[c].as_ref().map_or(Vec::new(), |d| d.1.clone()));
            self.hold_split(id, cols, made)?;
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok((id, [m, n]))
    }
}
