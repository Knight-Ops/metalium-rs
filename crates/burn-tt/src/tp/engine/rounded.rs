//! [`RoundedOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::RoundedOps;
use crate::server::{BlockArg, BufferId, DramBuffers};
use crate::tp::run::Map;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl<T: Transport> RoundedOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b, c]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_op_as(
                    s,
                    op,
                    m.id(a)?,
                    m.opt(b)?,
                    m.opt(c)?,
                    bf16.then_some(Elem::BF16),
                )
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add(a, b, bf16)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_whole(op, a, b, c, bf16)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a), b, c])?;
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise_op_as(
                s,
                op,
                m.id(a)?,
                m.opt(b)?,
                m.opt(c)?,
                bf16.then_some(Elem::BF16),
            )
        })
    }
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_blocks_as(
                    s,
                    op,
                    m.blk(a)?,
                    m.oblk(b)?,
                    m.oblk(c)?,
                    bf16.then_some(Elem::BF16),
                )
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add_blocks(a, b, bf16)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_eltwise(op, a, b, c, bf16)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)])?;
        let whole_rows = self.rows_whole(&[Some(a), b, c]);
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_blocks_as(
                s,
                op,
                m.blk(a)?,
                m.oblk(b)?,
                m.oblk(c)?,
                bf16.then_some(Elem::BF16),
            )
        };
        match whole_rows {
            true => self.row_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm_as(s, m.id(a)?, m.opt(gamma)?, eps, out)
        })
    }
}
