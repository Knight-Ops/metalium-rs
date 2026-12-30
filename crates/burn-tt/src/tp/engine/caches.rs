//! [`CacheOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::CacheOps;
use crate::server::{BufferId, DramBuffers};
use crate::tp::run::Map;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> CacheOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn causal_conv(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        taps: BufferId,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("causal_conv", |bf, s, m| {
            bf.causal_conv(
                s,
                m.id(x)?,
                x_cols,
                m.id(state)?,
                m.id(taps)?,
                dilation,
                epilogue,
            )
        })
    }
    fn conv_carry(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("conv_carry", |bf, s, m| {
            bf.conv_carry(s, m.id(x)?, x_cols, m.id(state)?, m.id(index)?)
        })
    }
    fn attention_chosen(
        &mut self,
        buffers: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the online attention is.
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("chosen attention", |bf, s, m| {
            let mut b = buffers;
            for x in &mut b {
                *x = m.id(*x)?;
            }
            bf.attention_chosen(s, b, shape, t, fidelity, budget)
        })
    }
    fn write_blocks(
        &mut self,
        buffers: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let mut write = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            let mut b = buffers;
            for x in &mut b {
                *x = m.id(*x)?;
            }
            bf.write_blocks(s, b, heads, d, into)
        };
        if into {
            let [(_, dims), _] = self.each("a cache's write", &mut write)?;
            return Ok((buffers[0], dims));
        }
        self.rep_op("a cache's write", write)
    }
    fn take_blocks(
        &mut self,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("a cache's blocks", |bf, s, m| {
            bf.take_blocks(s, m.id(cache)?, m.id(ids)?, d)
        })
    }
}
