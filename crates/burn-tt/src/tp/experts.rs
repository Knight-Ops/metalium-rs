//! Expert matrices dealt by expert, and the routed products that read them.
//!
//! A comment here that names the module docs means [`super`]'s.

use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::Session;
use tt_kernels::tensor::{Elem, Layout, Routed};

use super::place::expert_extent;
use super::probes::EXPERT_IDS_OFF;
use super::{ExpertBlocks, Experts, Local, Placed, TpEngine};
use crate::error::TtError;
use crate::profile::intern;
use crate::server::engine::BufferOps;
#[cfg(doc)]
use crate::server::engine::PlacementOps;
use crate::server::BufferId;

impl Experts {
    /// Whether `what`, a product of `mode` over blocks of `block` tiles, reads its `B` as these are dealt.
    pub(super) fn read_by(&self, mode: Routed, block: usize, what: &str) -> Result<(), TtError> {
        let extent = match self.by {
            ExpertBlocks::Rows => self.rows,
            ExpertBlocks::Columns => self.cols,
        };
        let reads = match mode {
            Routed::Rows => ExpertBlocks::Rows,
            Routed::Columns => ExpertBlocks::Columns,
        };
        match self.by == reads && extent == 2 * (self.held + 1) * block * 32 {
            true => Ok(()),
            false => Err(TtError::unsupported(format!(
                "tensor parallelism: {what} ({mode:?}, blocks of {block} tiles) over experts dealt \
                 by expert along dimension {} ({} a card and a zero block, {extent} in all)",
                self.by.dim(),
                self.held
            ))),
        }
    }
}

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// [`PlacementOps::place_experts`]: the matrix dealt as two halves of `held + 1`
    /// blocks, each card its own (its experts, then its zero block), by [`TpEngine::place_parts`]
    /// (`gate`/`up`, dimension 1) or [`TpEngine::place_rows`] (`down`, dimension 0).
    pub(super) fn place_by_expert(
        &mut self,
        id: BufferId,
        dim: usize,
        experts: usize,
    ) -> Result<(), TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Deal);
        // Dealt already, alike (a model's experts dealt as they are stored, then by the model).
        if let Some(Placed::Experts(x)) = self.placed.get(&id) {
            if x.by.dim() == dim && x.held * 2 == experts {
                return Ok(());
            }
        }
        self.gather(id)?;
        let [rows, cols] = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => {
                let t = self.bufs[0].operand(ids[0])?;
                if t.placement.layout() == Layout::ByColumn {
                    return Err(TtError::unsupported(
                        "tensor parallelism: an expert matrix already stored for the products \
                         (laid by column) cannot be dealt by expert: deal it before its stored \
                         format, each card's half then stored on its own",
                    ));
                }
                [t.rows, t.cols]
            }
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let (by, extent) = expert_extent([rows, cols], dim, experts)?;
        let half = extent / 2;
        match by {
            ExpertBlocks::Rows => self.place_rows(id, &[(extent, half)], false)?,
            ExpertBlocks::Columns => self.place_parts(id, &[(extent, half)], false)?,
        }
        let ids = match self.placed.get(&id) {
            Some(Placed::RowParts(r)) => r.ids,
            Some(Placed::Parts(p)) => [p.cards[0][0].id, p.cards[1][0].id],
            _ => unreachable!("placed by halves above"),
        };
        self.placed.insert(
            id,
            Placed::Experts(Experts {
                by,
                rows,
                cols,
                held: experts / 2,
                ids,
            }),
        );
        Ok(())
    }

    /// Each card's local expert ids for a routed product over experts dealt by expert:
    /// card 0 `fill(id, id >= held, held)`, card 1 `fill(id - held, id < held, held)` (an id
    /// the card does not hold names its zero block, `held`), on the card, made once for an ids
    /// buffer (its `gate`, `up` and `down` share them) and freed with it.
    pub(super) fn local_ids(
        &mut self,
        ids: BufferId,
        held: usize,
    ) -> Result<[BufferId; 2], TtError> {
        if let Some(l) = self.local_ids.get(&(ids, held)) {
            return Ok(*l);
        }
        use tt_kernels::sfpu::ops::kind_sfpu;
        let src = self.rep_ids_mapped(ids, "a routed product's ids")?;
        let int = |v: usize| f32::from_bits(v as i32 as u32);
        let off = usize::from(EXPERT_IDS_OFF.on());
        let mut out = [BufferId::MAX; 2];
        for c in 0..2 {
            let made = (|| -> Result<BufferId, TtError> {
                let s = self.mesh.card(c);
                let bf = &mut self.bufs[c];
                let test = match c {
                    0 => kind_sfpu::INT_GE_S,
                    _ => kind_sfpu::INT_LT_S,
                };
                let (oob, _) = bf.eltwise(s, test, int(held), src[c], None)?;
                let shifted = match c {
                    0 => Ok(src[c]),
                    _ => bf
                        .eltwise(s, kind_sfpu::INT_SUB_S, int(held - off), src[c], None)
                        .map(|r| r.0),
                };
                let local = shifted.as_ref().map_err(Clone::clone).and_then(|&x| {
                    bf.eltwise(s, kind_sfpu::INT_MASK_FILL, int(held), x, Some(oob))
                });
                if let Ok(x) = shifted {
                    if x != src[c] {
                        bf.free(s, x);
                    }
                }
                bf.free(s, oob);
                Ok(local?.0)
            })();
            match made {
                Ok(l) => out[c] = l,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), out[0]);
                    }
                    return Err(e);
                }
            }
        }
        self.local_ids.insert((ids, held), out);
        Ok(out)
    }

    /// A routed product whose `B` is dealt by expert: each card's product over its
    /// own experts (its local ids, [`TpEngine::local_ids`]). `gate`/`up` (`Columns`) give each
    /// card's own values ([`Local`]); `down` (`Rows`) gives each card's `K` half over its experts,
    /// held as the halves of their sum (card 0's first), as a row-parallel product's. Several rows
    /// at once (`A` of `t` rows, ids rows `row..row + t`): each card's product of the `t` rows is one
    /// op, and `down`'s `[t, N]` halves cross as one exchange (at most 16 rows,
    /// [`TpEngine::partials_as_halves`]), not one a row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_by_expert(
        &mut self,
        a: BufferId,
        x: Experts,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: Routed,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        x.read_by(mode, block, "a routed product")?;
        let local = self.local_ids(ids, x.held)?;
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Local(l)) => l.ids,
            _ => self.rep_ids_mapped(a, "a routed product's A")?,
        };
        let mut r = [(BufferId::MAX, [0usize; 2]); 2];
        for c in 0..2 {
            let s = self.mesh.card(c);
            match self.bufs[c].matmul_routed(
                s, a_ids[c], x.ids[c], local[c], row_k, block, mode, fidelity,
            ) {
                Ok(p) => r[c] = p,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), r[0].0);
                    }
                    return Err(e);
                }
            }
        }
        if r[0].1 != r[1].1 {
            self.free_both([r[0].0, r[1].0]);
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards' routed products made {:?} and {:?}",
                r[0].1, r[1].1
            )));
        }
        self.routed_result([r[0].0, r[1].0], r[0].1, row_k[1], block, mode)
    }

    /// Each card's routed product `p` of `k` experts, held as [`TpEngine::routed_by_expert`] says.
    fn routed_result(
        &mut self,
        p: [BufferId; 2],
        [m, n]: [usize; 2],
        k: usize,
        block: usize,
        mode: Routed,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        match mode {
            Routed::Columns => {
                let made = intern(format!("routed product of {k} experts, [{m}, {n}]"));
                let id = self.name(Placed::Local(Local { ids: p, made }));
                Ok((id, [m, n]))
            }
            Routed::Rows => {
                let k = k * block * 32;
                let made = format!("routed product {m}x{k}x{n}'s dense partials by expert");
                self.partials_as_halves(p, [m, n], intern(made))
            }
        }
    }

    /// [`TpEngine::routed_by_expert`] of several matrices dealt alike (a layer's `gate` and
    /// `up`) as one joined op on each card (`Session::matmul_routed_many`): the card-local ids
    /// once, each product's result each card's own, as each alone would make it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_by_expert_many(
        &mut self,
        a: BufferId,
        xs: &[Experts],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: Routed,
        fidelity: Fidelity,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let held = xs.first().map_or(0, |x| x.held);
        for x in xs {
            x.read_by(mode, block, "routed products as one op")?;
            if x.held != held {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: routed products as one op over {held} and {} experts a \
                     card",
                    x.held
                )));
            }
        }
        let local = self.local_ids(ids, held)?;
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Local(l)) => l.ids,
            _ => self.rep_ids_mapped(a, "a routed product's A")?,
        };
        let mut r: [Vec<(BufferId, [usize; 2])>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            let s = self.mesh.card(c);
            let bs: Vec<BufferId> = xs.iter().map(|x| x.ids[c]).collect();
            match self.bufs[c]
                .matmul_routed_many(s, a_ids[c], &bs, local[c], row_k, block, mode, fidelity)
            {
                Ok(p) => r[c] = p,
                Err(e) => {
                    if c == 1 {
                        for &(i, _) in &r[0] {
                            self.bufs[0].free(self.mesh.card(0), i);
                        }
                    }
                    return Err(e);
                }
            }
        }
        let shapes = |v: &[(BufferId, [usize; 2])]| v.iter().map(|p| p.1).collect::<Vec<_>>();
        if shapes(&r[0]) != shapes(&r[1]) || r[0].len() != xs.len() {
            for (c, made) in r.iter().enumerate() {
                for &(i, _) in made {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards' joined routed products made {:?} and {:?}",
                shapes(&r[0]),
                shapes(&r[1])
            )));
        }
        let [r0, r1] = r;
        let mut out = Vec::with_capacity(xs.len());
        let mut pairs = r0.into_iter().zip(r1);
        while let Some(((i0, dims), (i1, _))) = pairs.next() {
            let made = self.routed_result([i0, i1], dims, row_k[1], block, mode);
            match made {
                Ok(m) => out.push(m),
                Err(e) => {
                    for (i, _) in out {
                        self.free(i);
                    }
                    for ((i0, _), (i1, _)) in pairs {
                        self.free_both([i0, i1]);
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Each card's `[m, n]` F32 partial (`p`, freed here) held as the halves of their sum, card
    /// 0's first ([`Placed::Halves`]), as [`TpEngine::row_product`]'s dense form holds a
    /// row-parallel product's: each card's own in its block of a row-form tensor, sent dense,
    /// the other card's received and put back in its rows. At most 16 rows (a decode row's).
    fn partials_as_halves(
        &mut self,
        p: [BufferId; 2],
        dims: [usize; 2],
        made: &'static str,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let halves = self.cross_dense(dims, made, |e, c, own, sent| {
            let src = e.bufs[c].operand(p[c])?;
            let s = e.mesh.card(c);
            s.copy_into(&src, own)?;
            s.rows_to_dense(own, sent)?;
            Ok(())
        });
        self.free_both(p);
        self.hold_halves(halves?, dims, Elem::F32)
    }
}
