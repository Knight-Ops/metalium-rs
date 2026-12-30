//! [`AttentionOps`]: attention and the delta rule.

use crate::error::TtError;
use crate::server::{unsupported, BoundedSegment, BufferId};

/// Attention and the Gated DeltaNet's delta rule, each as one op.
pub trait AttentionOps {
    /// The Gated DeltaNet's delta rule for one token, as one op (`Session::delta_rule_with`):
    /// `[s, q, k, v, decay, beta]`, each value head's operands in `items`. The heads' output rows
    /// `[out_rows, out_cols]` first; then, unless `in_place` (which writes `s` itself), the new
    /// state.
    fn delta_rule(
        &mut self,
        _operands: [BufferId; 6],
        _in_place: bool,
        _items: &[tt_kernels::delta_rule::Item],
        _out: [usize; 2],
        _dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// The chunkwise delta rule's in-order part, as one op (`Session::delta_blocks_with`):
    /// `[s, w, u, qg, p, kdt, gamma, a]`, each value head's blocks in `items`. The blocks' outputs
    /// `[out_rows, out_cols]` first; then, unless `in_place` (which writes `s` itself), the new
    /// state.
    fn delta_blocks(
        &mut self,
        _operands: [BufferId; 8],
        _in_place: bool,
        _items: &[tt_kernels::delta_blocks::Item],
        _out: [usize; 2],
        _dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// The fused L1-resident chunkwise delta rule starting from token-major
    /// `[s, q, k, v, g, beta]` (`Session::delta_blocks_raw_with`).
    fn delta_blocks_raw(
        &mut self,
        _operands: [BufferId; 6],
        _in_place: bool,
        _dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// Attention for a few query rows a key/value head, as one op
    /// (`Session::attention_rows_with`): `[q, k, v, mask]`, each head's blocks in `items`, and
    /// `[bias, sink]` where its softmax has them (`attention::Softmax::BiasSink`).
    fn attention_rows(
        &mut self,
        _buffers: [BufferId; 4],
        _items: &[tt_kernels::attention::Item],
        _place: tt_kernels::attention::Placement,
        _dims: [usize; 4],
        _scale: f32,
        _sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A flash-style attention's whole rows (`Session::attention_online`): `[q, k, v, mask]`.
    #[allow(clippy::too_many_arguments)]
    fn attention_online(
        &mut self,
        _buffers: [BufferId; 4],
        _chains: &[tt_kernels::attention::OnlineChain],
        _dims: [usize; 3],
        _rows: usize,
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Attention whose scores are bounded (`Session::attention_bounded`): the queries, then each
    /// segment's `[k, v, bias]`.
    #[allow(clippy::too_many_arguments)]
    fn attention_bounded(
        &mut self,
        _q: BufferId,
        _segments: &[BoundedSegment],
        _chains: &[tt_kernels::attention_bounded::Chain],
        _dims: [usize; 3],
        _out: [usize; 2],
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A flash-style attention's block part (`Session::attention_partials`): `[q, k, v, mask,
    /// bias]`, each key/value head's blocks in `items` (those with a `block` read where `index`, an
    /// I32 buffer, and its bound name), the result's rows laid out by `layout`.
    #[allow(clippy::too_many_arguments)]
    fn attention_partials(
        &mut self,
        _buffers: [BufferId; 5],
        _items: &[tt_kernels::attention::BlockItem],
        _index: Option<(BufferId, usize)>,
        _dims: [usize; 4],
        _layout: [usize; 2],
        _rows: usize,
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}
