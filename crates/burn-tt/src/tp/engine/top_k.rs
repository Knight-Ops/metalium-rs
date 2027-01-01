//! [`TopKOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::TopKOps;
use crate::server::{BufferId, SortedBuffers};
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> TopKOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn pick_normalize(
        &mut self,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the pick it begins with.
        self.rep_op("pick_normalize", |bf, s, m| {
            bf.pick_normalize(s, m.id(x)?, m.id(ids)?, eps, scale)
        })
    }
    fn top_k_pick_normalize(
        &mut self,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        // Replicated, as the top-k and the pick it joins.
        let [a, b] = self.each("top_k_pick_normalize", |bf, s, m| {
            bf.top_k_pick_normalize(s, m.id(select)?, m.id(source)?, k, eps, scale)
        })?;
        Ok([self.rep([a[0], b[0]])?, self.rep([a[1], b[1]])?])
    }
    fn argmax_row(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.split_argmax(a)? {
            return Ok(r);
        }
        self.rep_op("argmax", |bf, s, m| bf.argmax_row(s, m.id(a)?))
    }
    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_ids(s, m.id(a)?, k))
    }
    fn top_k_pairs(
        &mut self,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_pairs(s, m.id(a)?, of_pairs))
    }
    fn top_k_candidates(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_candidates(s, m.id(a)?))
    }
    fn unselected_positions(
        &mut self,
        scores: BufferId,
        visible: BufferId,
        choice: tt_kernels::choice_mask::Choice,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("unselected_positions", |bf, s, m| {
            bf.unselected_positions(s, m.id(scores)?, m.id(visible)?, choice)
        })
    }
    fn wide_top_k_ids(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("wide_top_k_ids", |bf, s, m| {
            bf.wide_top_k_ids(s, m.id(a)?, m.id(limits)?, k)
        })
    }
    fn sort_planes(
        &mut self,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let [r0, r1] = self.each("sort", |bf, s, m| bf.sort_planes(s, m.id(a)?, spec))?;
        let keys = self.rep([r0.keys, r1.keys])?;
        let indices = match (r0.indices, r1.indices) {
            (Some(x), Some(y)) => Some(self.rep([x, y])?),
            _ => None,
        };
        Ok(SortedBuffers { keys, indices })
    }
}
