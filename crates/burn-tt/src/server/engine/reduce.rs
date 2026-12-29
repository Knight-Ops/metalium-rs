//! [`ReduceOps`]: reductions and norms.

use crate::error::TtError;
use crate::server::{unsupported, BufferId, SessionBacked};
use tt_kernels::tensor::Elem;

/// Reductions, and the norms and softmaxes built on them.
pub trait ReduceOps {
    fn pool_bf16(
        &mut self,
        _a: BufferId,
        _windows: &[Vec<[usize; 2]>],
        _divisors: &[usize],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The sum over rows of `a`, `[1, cols]`, left on the device.
    fn sum_rows(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `a` reduced over `axis` by `op`, left on the device
    /// (`tt_kernels::session::Session::reduce`).
    fn reduce(
        &mut self,
        _a: BufferId,
        _op: tt_kernels::sfpu::reduce::ReduceOp,
        _axis: tt_kernels::sfpu::reduce::Axis,
        _then: tt_kernels::tensor::ReduceThen,
        _reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Inclusive scan down matrix rows, keeping all prefixes resident.
    fn scan(
        &mut self,
        _a: BufferId,
        _op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Each row's `sqrt(mean(a a) + eps)`, `[rows, 1]`, left on the device
    /// (`tt_kernels::session::Session::rms`).
    fn rms(&mut self, _a: BufferId, _eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// An L2 clip, `a min(scale / (sqrt(sum(a a)) + eps), cap)` over each row, left on the device
    /// (`tt_kernels::session::Session::l2_clip`: the factor and its product, one op on a decode
    /// step's heads).
    fn l2_clip(
        &mut self,
        _a: BufferId,
        _eps: f32,
        _scale: f32,
        _cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `softmax(scale x, masked)` over each row of `x`, `mask` read for rows `r % mask_rows`,
    /// left on the device (`tt_kernels::session::Session::softmax_rows`).
    fn softmax_rows(
        &mut self,
        _x: BufferId,
        _mask: BufferId,
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Burn's plain softmax over each row of `x` (of `x * scale`, where given), as one op, its
    /// padding zeroed, left on the device (`tt_kernels::session::Session::softmax_short`).
    fn softmax_short(
        &mut self,
        _x: BufferId,
        _scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The column sums of `w`'s products with each column of `x` (`[rows, n]`) broadcast across
    /// it, left on the device (`tt_kernels::session::Session::sum_products_columns`): column `j`'s
    /// in row `32 j` of `[32 n, cols]`, or `[1, cols]` for one column. A router's scores.
    fn sum_products(
        &mut self,
        _w: BufferId,
        _x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `a / sqrt(mean(a a) + eps)` over each row, left on the device
    /// (`tt_kernels::session::Session::rms_norm`), times `gamma` (`[1, cols]`) if given.
    fn rms_norm(
        &mut self,
        _a: BufferId,
        _gamma: Option<BufferId>,
        _eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A grouped RMSNorm (`tt_kernels::session::Session::rms_norm_grouped_as`): each row's
    /// columns in groups of `group`, each divided by its own `sqrt(mean(g g) + eps)`, then times
    /// `gamma` (`[1, cols]`) if given; rounded once to BF16 where `bf16`.
    fn rms_norm_grouped(
        &mut self,
        _a: BufferId,
        _gamma: Option<BufferId>,
        _group: usize,
        _eps: f32,
        _bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A grouped RMSNorm over each group's `[rows, width]` block of `src`, read where it lies
    /// (`tt_kernels::session::Session::rms_norm_grouped_blocks_as`): a view's
    /// heads as tile-aligned blocks, no copy of them made first. `gamma` `[1, groups width]` or
    /// `[1, width]`.
    fn rms_norm_blocks(
        &mut self,
        _src: BufferId,
        _rows: usize,
        _width: usize,
        _at: Vec<[usize; 2]>,
        _gamma: Option<BufferId>,
        _eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> ReduceOps for E {
    fn pool_bf16(
        &mut self,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.pool_bf16(session, a, windows, divisors, dims)
    }
    fn sum_rows(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.sum_rows(session, a)
    }
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.reduce(session, a, op, axis, then, reorder)
    }
    fn scan(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.scan(session, a, op)
    }
    fn rms(&mut self, a: BufferId, eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.rms(session, a, eps)
    }
    fn l2_clip(
        &mut self,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.l2_clip(session, a, eps, scale, cap)
    }
    fn softmax_rows(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.softmax_rows(session, x, mask, scale)
    }
    fn softmax_short(
        &mut self,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.softmax_short(session, x, scale)
    }
    fn sum_products(
        &mut self,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.sum_products(session, w, x)
    }
    fn rms_norm(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.rms_norm(session, a, gamma, eps)
    }
    fn rms_norm_grouped(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        bufs.rms_norm_grouped(session, a, gamma, group, eps, out)
    }
    fn rms_norm_blocks(
        &mut self,
        src: BufferId,
        rows: usize,
        width: usize,
        at: Vec<[usize; 2]>,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.rms_norm_blocks(session, src, rows, width, &at, gamma, eps)
    }
}
