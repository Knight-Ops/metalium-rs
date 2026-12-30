//! [`EltwiseOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::EltwiseOps;
use crate::server::{BlockArg, BufferId, DramBuffers, Float, PowArg, Rounding};
use crate::tp::run::Map;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::sfpu::SfpuOp;

impl<T: Transport> EltwiseOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn eltwise(
        &mut self,
        kind: SfpuOp,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise(s, kind, scalar, m.id(a)?, m.opt(b)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b)) = (kind, b) {
            if let Some(r) = self.halves_add(a, b, Rounding::None)? {
                return Ok(r);
            }
        }
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise(s, kind, scalar, m.id(a)?, m.opt(b)?)
        })
    }
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b, c]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_op(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add(a, b, Rounding::None)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_whole(op, a, b, c, Rounding::None)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a), b, c])?;
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise_op(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?)
        })
    }
    fn eltwise_blocks(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_blocks(s, op, m.blk(a)?, m.oblk(b)?, m.oblk(c)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add_blocks(a, b, Rounding::None)? {
                return Ok(r);
            }
        }
        // F32 operands split alike stay split (the reference route's `silu * up`, `down`'s `K`
        // halves in the Megatron layout), as `eltwise_blocks_as`'s do.
        if let Some(r) = self.split_eltwise(op, a, b, c, Rounding::None)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)])?;
        let whole_rows = self.rows_whole(&[Some(a), b, c]);
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_blocks(s, op, m.blk(a)?, m.oblk(b)?, m.oblk(c)?)
        };
        match whole_rows {
            true => self.row_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        out: Float,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.split_rope(x, cos, sin, head, out)? {
            return Ok(r);
        }
        self.rep_op("rope", |bf, s, m| {
            bf.rope_blocks(s, m.blk(x)?, m.blk(cos)?, m.blk(sin)?, head, out)
        })
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pow", |bf, s, m| bf.pow(s, m.id(x)?, m.pow(y)?))
    }
    fn eltwise_spread(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let run = move |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_spread(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?, spread)
        };
        match self.any_local(&[Some(a), b, c]) {
            true => self.local_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
}
