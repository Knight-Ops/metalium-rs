//! Mixture-of-experts layers and hyper-connections: route tables, routed and grouped products.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::engine::MoeOps;
use crate::server::{
    BufferId, DramBuffers, GroupedFilter, GroupedMoe, GroupedProduct, HyperBoundary, RoutedProduct,
};
use tt_kernels::hyper_fused::{ReadWeights, Streams};
use tt_kernels::matmul::Fidelity;
use tt_kernels::moe_fused::Experts;
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem};

impl DramBuffers {
    pub fn matmul_routed<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        of: RoutedProduct,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tb, ti) = (
            self.get(a)?.clone(),
            self.get(b)?.clone(),
            self.get(ids)?.clone(),
        );
        let c = s
            .matmul_routed(&ta, &tb, &of.routes(&ti), fidelity, Elem::F32)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn matmul_routed_many<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        of: RoutedProduct,
        fidelity: Fidelity,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let (ta, ti) = (self.get(a)?.clone(), self.get(ids)?.clone());
        let tbs = bs
            .iter()
            .map(|&b| self.get(b).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&DramTensor> = tbs.iter().collect();
        let cs = s
            .matmul_routed_many(&ta, &refs, &of.routes(&ti), fidelity, Elem::F32)
            .map_err(TtError::from)?;
        Ok(cs.into_iter().map(|c| self.insert(c)).collect())
    }

    /// [`MoeOps::route_pages`] on a session: `ids` local to `experts` experts (`0..E`, `E` a pick
    /// elsewhere), unused pages naming `unused`'s block, then the
    /// pages' ids moved past the first half's zero block where `halves_at` (the one-card halves
    /// layout: an expert at or past `h` is block `e + 1`).
    pub fn route_pages<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        ids: BufferId,
        experts: usize,
        unused: tt_kernels::route::Unused,
        halves_at: Option<usize>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        use tt_kernels::route::RouteShape;
        let ti = self.get(ids)?.clone();
        let shape = RouteShape {
            tokens: ti.rows,
            k: ti.cols,
            experts,
            unused,
        };
        let plan = match self.route_plans.entry(shape) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(s.route_plan(shape).map_err(TtError::from)?)
            }
        };
        let pages = s.route_pages(&ti, plan).map_err(TtError::from)?;
        let page_ids = match halves_at {
            None => pages.page_ids,
            Some(h) => {
                use tt_kernels::sfpu::ops::kind_sfpu;
                let int = |v: usize| f32::from_bits(v as i32 as u32);
                let op = |kind, scalar| tt_kernels::tensor::Eltwise {
                    kind,
                    scalar,
                    scalar2: 0.0,
                };
                let past = s
                    .eltwise(op(kind_sfpu::INT_GE_S, int(h)), &pages.page_ids, None)
                    .map_err(TtError::from)?;
                let moved = s
                    .eltwise(
                        op(kind_sfpu::INT_ADD, 0.0),
                        &pages.page_ids,
                        Some(&past.retyped(Elem::I32).map_err(TtError::from)?),
                    )
                    .map_err(TtError::from)?;
                s.free(past).map_err(TtError::from)?;
                s.free(pages.page_ids).map_err(TtError::from)?;
                moved
            }
        };
        Ok(vec![
            self.insert(page_ids),
            self.insert(pages.page_rows),
            self.insert(pages.page_picks),
            self.insert(pages.slot_of),
        ])
    }

    pub fn matmul_grouped<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        of: GroupedProduct,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tb, tp) = (
            self.get(a)?.clone(),
            self.get(b)?.clone(),
            self.get(pid)?.clone(),
        );
        let c = s
            .matmul_grouped(&of.grouped(&ta, &tb, &tp), fidelity, Elem::F32)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn matmul_grouped_dense<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        of: GroupedProduct,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tb, tp) = (
            self.get(a)?.clone(),
            self.get(b)?.clone(),
            self.get(pid)?.clone(),
        );
        let dense = s
            .matmul_grouped_dense(&of.grouped(&ta, &tb, &tp), fidelity)
            .map_err(TtError::from)?;
        Ok(self.insert(dense.into_slots()))
    }

    pub fn moe_grouped_fused<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        of: GroupedMoe,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let t = of.renamed(|id| self.get(id).cloned())?;
        let dense = s
            .moe_grouped_fused(
                &t.x,
                Experts {
                    page_rows: &t.page_rows,
                    wp: &t.wp,
                    pid: &t.pid,
                    gate: &t.gate,
                    up: &t.up,
                    down: &t.down,
                    block: t.block,
                    skip: t.skip,
                },
                fidelity,
                t.hidden,
            )
            .map_err(TtError::from)?;
        Ok(self.insert(dense.into_slots()))
    }

    pub fn hyper_write_norm<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [x, y, w, scale]: [BufferId; 4],
        streams: usize,
        eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let (tx, ty, tw, ts) = (
            self.get(x)?.clone(),
            self.get(y)?.clone(),
            self.get(w)?.clone(),
            self.get(scale)?.clone(),
        );
        let (x_next, xn) = s
            .hyper_write_norm(&tx, &ty, &tw, &ts, streams, eps)
            .map_err(TtError::from)?;
        Ok(vec![self.insert(x_next), self.insert(xn)])
    }

    pub fn sum_norm_add<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let t: Vec<_> = ids
            .iter()
            .map(|&id| self.operand(id))
            .collect::<Result<_, _>>()?;
        if t.len() != 4 + usize::from(then.is_some()) {
            return Err(TtError::Device(format!(
                "a stream's sum and norm of {} buffers",
                t.len()
            )));
        }
        let then = then.map(|elem| (&t[4], eps[1], elem));
        let (y, normed) = s
            .sum_norm_add([&t[0], &t[1]], (&t[3], eps[0]), &t[2], then)
            .map_err(TtError::from)?;
        let made = std::iter::once(y).chain(normed);
        Ok(made.map(|t| self.insert_any(t)).collect())
    }

    pub fn grouped_filter<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        ids: &[BufferId],
        shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let t: Vec<_> = ids
            .iter()
            .map(|&id| self.operand(id))
            .collect::<Result<_, _>>()?;
        let parts = 3 + usize::from(shape.add);
        if t.len() <= parts {
            return Err(TtError::Device(format!(
                "a grouped filter of {} buffers",
                t.len()
            )));
        }
        let out = s
            .grouped_filter(tt_kernels::grouped_filter::Filter {
                parts: &t[parts..].iter().collect::<Vec<_>>(),
                projected: &t[0],
                taps: shape.taps,
                fixed: [&t[1], &t[2]],
                add: shape.add.then(|| &t[3]),
                block: shape.block,
                out: shape.out,
                stack: None,
            })
            .map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }

    pub fn hyper_read_mix<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        m_low: BufferId,
        w_up: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tm, tw, tx) = (
            self.get(m_low)?.clone(),
            self.get(w_up)?.clone(),
            self.get(xn)?.clone(),
        );
        let out = s
            .hyper_read_mix(&tm, &tw, &tx, streams, fidelity)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn hyper_boundary<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        of: HyperBoundary,
        fidelity: Fidelity,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let t = of.renamed(|id| self.operand(id))?;
        let streams = Streams {
            x: &t.x,
            y: &t.y,
            w: &t.w,
            count: t.streams,
        };
        let weights = ReadWeights {
            scale: &t.scale,
            eps: t.eps,
            down: &t.down,
            up: &t.up,
            inject: &t.inject,
        };
        let made = s.hyper_boundary(streams, weights, fidelity)?;
        let made = made.ok_or_else(|| {
            TtError::Device("a hyper-connection's boundary its caller has not checked".into())
        })?;
        Ok(made.map(|t| self.insert(t)).to_vec())
    }

    pub fn select_dense<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        slots: BufferId,
        [rows, cols]: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Whole tile columns have no padding datums past `cols`; a ragged table's are unknown.
        let pad = match cols % 32 {
            0 => tt_kernels::tensor::Pad::Zero,
            _ => tt_kernels::tensor::Pad::Undefined,
        };
        let table =
            tt_kernels::index::DenseRows::from_slots(self.get(slots)?.clone(), rows, cols, pad)
                .map_err(TtError::from)?;
        let indices = self.get(indices)?.clone();
        let out = s.select_dense(&table, &indices).map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn combine_dense<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        slots: BufferId,
        [rows, cols]: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // As [`DramBuffers::select_dense`]: whole tile columns have no padding datums past `cols`.
        let pad = match cols % 32 {
            0 => tt_kernels::tensor::Pad::Zero,
            _ => tt_kernels::tensor::Pad::Undefined,
        };
        let table =
            tt_kernels::index::DenseRows::from_slots(self.get(slots)?.clone(), rows, cols, pad)
                .map_err(TtError::from)?;
        let picks = self.get(picks)?.clone();
        let out = s.combine_dense(&table, &picks).map_err(TtError::from)?;
        Ok(self.insert(out))
    }
}
