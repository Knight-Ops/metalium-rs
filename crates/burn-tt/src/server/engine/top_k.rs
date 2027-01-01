//! [`TopKOps`]: the largest elements of rows.

use crate::error::TtError;
use crate::server::{unsupported, BufferId, SessionBacked, SortedBuffers};

/// A row's largest elements, a router's picks among them, and sorting.
pub trait TopKOps {
    /// A router's weights from its picks, `x[r, ids[r, j]] / (sum_j + eps) * scale`, as one op,
    /// left on the device (`tt_kernels::session::Session::pick_normalize`).
    fn pick_normalize(
        &mut self,
        _x: BufferId,
        _ids: BufferId,
        _eps: Option<f32>,
        _scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A router's choice of `k` by `select` and the normalised picks of `source` at it,
    /// `[ids, weights]` (`tt_kernels::session::Session::top_k_pick_normalize`).
    fn top_k_pick_normalize(
        &mut self,
        _select: BufferId,
        _source: BufferId,
        _k: usize,
        _eps: Option<f32>,
        _scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        Err(unsupported())
    }
    /// The index of a `[1, cols]` row's largest element, `[1, 1]` I32, left on the device
    /// (`tt_kernels::session::Session::argmax_row`).
    fn argmax_row(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The indices of each row's `k` largest elements, ascending, `[rows, k]` I32, left on the
    /// device (`tt_kernels::session::Session::top_k_ids`).
    fn top_k_ids(&mut self, _a: BufferId, _k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Each row's 16 largest elements, best first, then their indices, `[rows, 32]` F32, left on
    /// the device; with `of_pairs` the best of such results side by side
    /// (`tt_kernels::session::Session::top_k_pairs`).
    fn top_k_pairs(
        &mut self,
        _a: BufferId,
        _of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Each row's short lists of its largest elements, `[rows, 64 runs]` F32, left on the device
    /// (`tt_kernels::session::Session::top_k_candidates`).
    fn top_k_candidates(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The mask of each row's `k` best blocks of positions, a Bool `[rows, cols block]` left on the device
    /// (`tt_kernels::session::Session::unselected_positions`).
    fn unselected_positions(
        &mut self,
        _scores: BufferId,
        _visible: BufferId,
        _choice: tt_kernels::choice_mask::Choice,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The ids of each row's `k` largest of its first `limits[r]` scores, ascending, 0 past them,
    /// an I32 `[rows, k]` left on the device (`tt_kernels::session::Session::wide_top_k_ids`).
    fn wide_top_k_ids(
        &mut self,
        _a: BufferId,
        _limits: BufferId,
        _k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Sort every problem of `a`, a plane matrix (`tt_kernels::sfpu::sort`),
    /// along its axis positions: the sorted keys and, if `spec.indices`, the
    /// original indices. Both stay on the device.
    fn sort_planes(
        &mut self,
        _a: BufferId,
        _spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> TopKOps for E {
    fn pick_normalize(
        &mut self,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.pick_normalize(session, x, ids, eps, scale)
    }
    fn top_k_pick_normalize(
        &mut self,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        let (bufs, session) = self.resident();
        bufs.top_k_pick_normalize(session, select, source, k, eps, scale)
    }
    fn argmax_row(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.argmax_row(session, a)
    }
    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.top_k_ids(session, a, k)
    }
    fn top_k_pairs(
        &mut self,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.top_k_pairs(session, a, of_pairs)
    }
    fn top_k_candidates(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.top_k_candidates(session, a)
    }
    fn unselected_positions(
        &mut self,
        scores: BufferId,
        visible: BufferId,
        choice: tt_kernels::choice_mask::Choice,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.unselected_positions(session, scores, visible, choice)
    }
    fn wide_top_k_ids(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.wide_top_k_ids(session, a, limits, k)
    }
    fn sort_planes(
        &mut self,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let (bufs, session) = self.resident();
        bufs.sort_planes(session, a, spec)
    }
}
