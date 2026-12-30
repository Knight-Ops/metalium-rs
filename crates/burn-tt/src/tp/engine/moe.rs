//! [`MoeOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::{BufferOps, MoeOps};
use crate::server::{BufferId, GroupedFilter};
use crate::tp::{intern, Experts, Local, Placed, TpEngine};
use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl<T: Transport> MoeOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn matmul_routed(
        &mut self,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if let Some(Placed::Experts(x)) = self.placed.get(&b).cloned() {
            return self.routed_by_expert(a, x, ids, row_k, block, mode, f);
        }
        self.rep_op("matmul_routed", |bf, s, m| {
            bf.matmul_routed(s, m.id(a)?, m.id(b)?, m.id(ids)?, row_k, block, mode, f)
        })
    }
    fn matmul_routed_many(
        &mut self,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let experts: Vec<Experts> = bs
            .iter()
            .filter_map(|b| match self.placed.get(b) {
                Some(Placed::Experts(x)) => Some(x.clone()),
                _ => None,
            })
            .collect();
        if experts.len() == bs.len() {
            return self.routed_by_expert_many(a, &experts, ids, row_k, block, mode, f);
        }
        // Weights not dealt by expert: each product its own op, as one alone.
        let mut out = Vec::with_capacity(bs.len());
        for &b in bs {
            match self.matmul_routed(a, b, ids, row_k, block, mode, Some(f)) {
                Ok(r) => out.push(r),
                Err(e) => {
                    for (i, _) in out {
                        self.free(i);
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
    fn route_pages(
        &mut self,
        ids: BufferId,
        experts: usize,
        zeros: crate::Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        if zeros != crate::Zeros::Halves || experts % 2 != 0 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a route table over {experts} experts not dealt by expert \
                 (their halves layout)"
            )));
        }
        // Each card's table of its own experts: ids local to its half (`E` = `held` a pick on
        // the other card), unused pages naming its zero block.
        let held = experts / 2;
        let local = self.local_ids(ids, held)?;
        let mut r: [Vec<(BufferId, [usize; 2])>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            let s = self.mesh.card(c);
            match self.bufs[c].route_pages(
                s,
                local[c],
                held,
                tt_kernels::route::Unused::ZeroBlock,
                None,
            ) {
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
        let made = intern(format!("the route table of each card's {held} experts"));
        let mut out = Vec::with_capacity(4);
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = self.name(Placed::Local(Local {
                ids: [a.0, b.0],
                made,
            }));
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn matmul_grouped(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        // Experts dealt by expert: each card's pages (and their ids, local to its
        // experts and its zero block) against its own half, a result local to each card; the
        // combine after the products sums the cards' halves.
        if let Some(Placed::Experts(x)) = self.placed.get(&b).cloned() {
            let dim = match mode {
                tt_kernels::tensor::Routed::Columns => 1,
                tt_kernels::tensor::Routed::Rows => 0,
            };
            let extent = if x.dim == 1 { x.cols } else { x.rows };
            if x.dim != dim || extent != 2 * (x.held + 1) * block * 32 {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: a grouped product ({mode:?}, blocks of {block} tiles) \
                     over experts dealt by expert along dimension {} ({} a card and a zero \
                     block, {extent} in all)",
                    x.dim, x.held
                )));
            }
            return self.local_op("matmul_grouped", |bf, s, m| {
                bf.matmul_grouped(s, m.id(a)?, x.ids[m.card], m.id(pid)?, block, mode, f, skip)
            });
        }
        if self.any_local(&[Some(a), Some(pid)]) {
            return self.local_op("matmul_grouped", |bf, s, m| {
                bf.matmul_grouped(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
            });
        }
        self.rep_op("matmul_grouped", |bf, s, m| {
            bf.matmul_grouped(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
        })
    }
    fn matmul_grouped_dense(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        // Experts dealt by expert combine over the cards from tiles (`PlacementOps::sum_cards`).
        if let Some(Placed::Experts(_)) = self.placed.get(&b) {
            return Err(TtError::unsupported(
                "tensor parallelism: a grouped product written as dense rows over experts dealt \
                 by expert (their combine sums the cards' tiles)"
                    .to_string(),
            ));
        }
        if self.any_local(&[Some(a), Some(pid)]) {
            return self.local_op("matmul_grouped_dense", |bf, s, m| {
                bf.matmul_grouped_dense(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
            });
        }
        self.rep_op("matmul_grouped_dense", |bf, s, m| {
            bf.matmul_grouped_dense(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
        })
    }
    fn moe_grouped_fused(
        &mut self,
        x: BufferId,
        page_rows: BufferId,
        wp: BufferId,
        gate: BufferId,
        up: BufferId,
        down: BufferId,
        pid: BufferId,
        block: usize,
        fidelity: Option<Fidelity>,
        h_bf16: bool,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if matches!(self.placed.get(&gate), Some(Placed::Experts(_)))
            || matches!(self.placed.get(&up), Some(Placed::Experts(_)))
            || matches!(self.placed.get(&down), Some(Placed::Experts(_)))
        {
            return Err(TtError::unsupported(
                "tensor parallelism: fused grouped MoE over experts dealt by expert".to_string(),
            ));
        }
        if self.any_local(&[Some(x), Some(page_rows), Some(wp), Some(pid)]) {
            return self.local_op("moe_grouped_fused", |bf, s, m| {
                bf.moe_grouped_fused(
                    s,
                    m.id(x)?,
                    m.id(page_rows)?,
                    m.id(wp)?,
                    m.id(gate)?,
                    m.id(up)?,
                    m.id(down)?,
                    m.id(pid)?,
                    block,
                    f,
                    h_bf16,
                    skip,
                )
            });
        }
        self.rep_op("moe_grouped_fused", |bf, s, m| {
            bf.moe_grouped_fused(
                s,
                m.id(x)?,
                m.id(page_rows)?,
                m.id(wp)?,
                m.id(gate)?,
                m.id(up)?,
                m.id(down)?,
                m.id(pid)?,
                block,
                f,
                h_bf16,
                skip,
            )
        })
    }
    fn sum_norm_add(
        &mut self,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let local = self.any_local(&ids.iter().map(|&i| Some(i)).collect::<Vec<_>>());
        let r = self.each_with("sum_norm_add", None, local, |bf, s, m| {
            let ids: Vec<_> = ids.iter().map(|&i| m.id(i)).collect::<Result<_, _>>()?;
            bf.sum_norm_add(s, &ids, eps, then)
        })?;
        if r[0].len() != r[1].len() || r[0].iter().zip(&r[1]).any(|(a, b)| a.1 != b.1) {
            for (c, list) in r.into_iter().enumerate() {
                for (i, _) in list {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(
                "tensor parallelism: the cards made mismatched sum_norm_add outputs".into(),
            ));
        }
        let mut out = Vec::with_capacity(r[0].len());
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = if local {
                self.name(Placed::Local(Local {
                    ids: [a.0, b.0],
                    made: intern("sum_norm_add of each card's own".to_string()),
                }))
            } else {
                self.rep([*a, *b])?.0
            };
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn hyper_write_norm(
        &mut self,
        x: BufferId,
        y: BufferId,
        w: BufferId,
        scale: BufferId,
        streams: usize,
        eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let local = self.any_local(&[Some(x), Some(y), Some(w), Some(scale)]);
        let r = self.each_with("hyper_write_norm", None, local, |bf, s, m| {
            bf.hyper_write_norm(s, m.id(x)?, m.id(y)?, m.id(w)?, m.id(scale)?, streams, eps)
        })?;
        if r[0].len() != r[1].len() || r[0].iter().zip(&r[1]).any(|(a, b)| a.1 != b.1) {
            for (c, list) in r.into_iter().enumerate() {
                for (i, _) in list {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(
                "tensor parallelism: the cards made mismatched hyper_write_norm outputs".into(),
            ));
        }
        let mut out = Vec::with_capacity(r[0].len());
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = if local {
                self.name(Placed::Local(Local {
                    ids: [a.0, b.0],
                    made: intern("hyper_write_norm of each card's experts".to_string()),
                }))
            } else {
                self.rep([*a, *b])?.0
            };
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn grouped_filter(
        &mut self,
        ids: &[BufferId],
        shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let local = self.any_local(&ids.iter().map(|&i| Some(i)).collect::<Vec<_>>());
        if local {
            return self.local_op("grouped_filter", |bf, s, m| {
                let ids: Vec<_> = ids.iter().map(|&i| m.id(i)).collect::<Result<_, _>>()?;
                bf.grouped_filter(s, &ids, shape)
            });
        }
        self.rep_op("grouped_filter", |bf, s, m| {
            let ids: Vec<_> = ids.iter().map(|&i| m.id(i)).collect::<Result<_, _>>()?;
            bf.grouped_filter(s, &ids, shape)
        })
    }
    fn hyper_read_mix(
        &mut self,
        m_low: BufferId,
        w_up: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if self.any_local(&[Some(m_low), Some(w_up), Some(xn)]) {
            return self.local_op("hyper_read_mix", |bf, s, m| {
                bf.hyper_read_mix(s, m.id(m_low)?, m.id(w_up)?, m.id(xn)?, streams, f)
            });
        }
        self.rep_op("hyper_read_mix", |bf, s, m| {
            bf.hyper_read_mix(s, m.id(m_low)?, m.id(w_up)?, m.id(xn)?, streams, f)
        })
    }
    fn select_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(slots), Some(indices)]) {
            return self.local_op("select_dense", |bf, s, m| {
                bf.select_dense(s, m.id(slots)?, table, m.id(indices)?)
            });
        }
        self.rep_op("select_dense", |bf, s, m| {
            bf.select_dense(s, m.id(slots)?, table, m.id(indices)?)
        })
    }
    fn combine_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(slots), Some(picks)]) {
            return self.local_op("combine_dense", |bf, s, m| {
                bf.combine_dense(s, m.id(slots)?, table, m.id(picks)?)
            });
        }
        self.rep_op("combine_dense", |bf, s, m| {
            bf.combine_dense(s, m.id(slots)?, table, m.id(picks)?)
        })
    }
}
