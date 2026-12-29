//! [`CacheOps`]: a decoder's caches.

use crate::error::TtError;
use crate::server::{unsupported, BufferId, SessionBacked};

/// What a decoder keeps between tokens: a cache laid by block, attention over it, and a causal
/// convolution's window.
pub trait CacheOps {
    /// Rows that each chose their keys (`Session::attention_chosen`): `[q, k, v, ids, skip]`, `t`
    /// positions.
    fn attention_chosen(
        &mut self,
        _buffers: [BufferId; 5],
        _shape: tt_kernels::chosen_attention::Shape,
        _t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Positions written into a cache laid by block (`Session::write_blocks`): `[cache, positions,
    /// values]`, each head's rows of `d` columns from `heads[h]`. Into the cache itself with
    /// `into`, else into a copy, which is what is returned.
    fn write_blocks(
        &mut self,
        _buffers: [BufferId; 3],
        _heads: &[[usize; 2]],
        _d: usize,
        _into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Blocks of such a cache as rows (`Session::take_blocks`).
    fn take_blocks(
        &mut self,
        _cache: BufferId,
        _ids: BufferId,
        _d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The causal depthwise convolution of `x` (`[t, c]`) after `state`'s rows with `taps`
    /// (`[k, c]`) at `dilation`, then `epilogue`, left on the device
    /// (`tt_kernels::session::Session::causal_conv`).
    #[allow(clippy::too_many_arguments)]
    fn causal_conv(
        &mut self,
        _x: BufferId,
        _x_cols: Option<tt_kernels::causal_conv::Cols>,
        _state: BufferId,
        _taps: BufferId,
        _dilation: usize,
        _epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A padded chunk's next convolution state: the rows of the window `[state, x]` (`x` the
    /// column window `x_cols` of its buffer) that `index` names, left on the device
    /// (`tt_kernels::session::Session::conv_carry`).
    fn conv_carry(
        &mut self,
        _x: BufferId,
        _x_cols: Option<tt_kernels::causal_conv::Cols>,
        _state: BufferId,
        _index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> CacheOps for E {
    fn attention_chosen(
        &mut self,
        buffers: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (fidelity, budget) = (self.fidelity(), self.budget());
        let (bufs, session) = self.resident()?;
        bufs.attention_chosen(session, buffers, shape, t, fidelity, budget)
    }
    fn write_blocks(
        &mut self,
        buffers: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.write_blocks(session, buffers, heads, d, into)
    }
    fn take_blocks(
        &mut self,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.take_blocks(session, cache, ids, d)
    }
    fn causal_conv(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        taps: BufferId,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.causal_conv(session, x, x_cols, state, taps, dilation, epilogue)
    }
    fn conv_carry(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident()?;
        bufs.conv_carry(session, x, x_cols, state, index)
    }
}
