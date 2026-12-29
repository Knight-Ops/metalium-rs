//! [`ReduceOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::ReduceOps;
use crate::server::{BufferId, DramBuffers};
use crate::tp::run::Map;
use crate::tp::{Placed, TpEngine};
use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl<T: Transport> ReduceOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn pool_bf16(
        &mut self,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pool", |b, s, m| {
            b.pool_bf16(s, m.id(a)?, windows, divisors, dims)
        })
    }
    fn sum_rows(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("sum", |bf, s, m| bf.sum_rows(s, m.id(a)?))
    }
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.reduce(s, m.id(a)?, op, axis, then, reorder)
        };
        // Along a row only: a reduction over rows would mix the cards' rows.
        match axis {
            tt_kernels::sfpu::reduce::Axis::Cols => self.row_op("reduce", run),
            tt_kernels::sfpu::reduce::Axis::Rows => self.rep_op("reduce", run),
        }
    }
    fn rms(&mut self, a: BufferId, eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms", |bf, s, m| bf.rms(s, m.id(a)?, eps))
    }
    fn l2_clip(
        &mut self,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("l2_clip", |bf, s, m| {
            bf.l2_clip(s, m.id(a)?, eps, scale, cap)
        })
    }
    fn softmax_rows(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if matches!(self.placed.get(&x), Some(Placed::Rows(_))) {
            return self.softmax_heads(x, mask, scale);
        }
        self.rep_op("softmax", |bf, s, m| {
            bf.softmax_rows(s, m.id(x)?, m.id(mask)?, scale)
        })
    }
    fn softmax_short(
        &mut self,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Row by row, as the reductions over columns it is made of: each card its rows, or the
        // whole tensor on every card.
        self.row_op("softmax_short", |bf, s, m| {
            bf.softmax_short(s, m.id(x)?, scale)
        })
    }
    fn sum_products(
        &mut self,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as a router's matrix and its token are.
        self.rep_op("sum_products", |bf, s, m| {
            bf.sum_products(s, m.id(w)?, m.id(x)?)
        })
    }
    fn rms_norm(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm(s, m.id(a)?, m.opt(gamma)?, eps)
        })
    }
    fn rms_norm_grouped(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        self.rep_op("rms_norm_grouped", |bf, s, m| {
            bf.rms_norm_grouped(s, m.id(a)?, m.opt(gamma)?, group, eps, out)
        })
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
        self.rep_op("rms_norm_blocks", |bf, s, m| {
            bf.rms_norm_blocks(s, m.id(src)?, rows, width, &at, m.opt(gamma)?, eps)
        })
    }
    fn scan(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("scan", |bf, s, m| bf.scan(s, m.id(a)?, op))
    }
}
