//! [`AttentionOps`]: attention and the delta rule.

use crate::error::TtError;
use crate::server::{
    unsupported, AttentionGradient, AttentionOperands, BoundedAttention, BoundedSegment, BufferId,
    DeltaJobs, OnlineAttention, PartialsAttention, PartialsOperands, RowsAttention, Update,
};

/// Attention and the Gated DeltaNet's delta rule, each as one op.
pub trait AttentionOps {
    /// The Gated DeltaNet's delta rule for one token, as one op (`Session::delta_rule_with`):
    /// `[s, q, k, v, decay, beta]`. The heads' output rows first; then, where `update` is
    /// [`Update::Fresh`], the new state.
    fn delta_rule(
        &mut self,
        _operands: [BufferId; 6],
        _update: Update,
        _jobs: &DeltaJobs<tt_kernels::delta_rule::Item>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// The chunkwise delta rule's in-order part, as one op (`Session::delta_blocks_with`):
    /// `[s, w, u, qg, p, kdt, gamma, a]`. The blocks' outputs first; then, where `update` is
    /// [`Update::Fresh`], the new state.
    fn delta_blocks(
        &mut self,
        _operands: [BufferId; 8],
        _update: Update,
        _jobs: &DeltaJobs<tt_kernels::delta_blocks::Item>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// The fused L1-resident chunkwise delta rule starting from token-major
    /// `[s, q, k, v, g, beta]` (`Session::delta_blocks_raw_with`), of `dims` `[kh, vh, kd, vd]`.
    fn delta_blocks_raw(
        &mut self,
        _operands: [BufferId; 6],
        _update: Update,
        _dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// Attention for a few query rows a key/value head, as one op (`Session::attention_rows`), and
    /// `[bias, sink]` where its softmax has them (`attention::Softmax::BiasSink`).
    fn attention_rows(
        &mut self,
        _of: AttentionOperands,
        _sinks: Option<[BufferId; 2]>,
        _asked: &RowsAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Attention's backward pass up to its last two products (`Session::attention_gradient`), for the gradient
    /// `grad` of its result: the probabilities, the scores' gradient and the queries'.
    fn attention_gradient(
        &mut self,
        _of: AttentionOperands,
        _grad: BufferId,
        _asked: &AttentionGradient,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// A flash-style attention's whole rows (`Session::attention_online`).
    fn attention_online(
        &mut self,
        _of: AttentionOperands,
        _asked: &OnlineAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Attention whose scores are bounded (`Session::attention_bounded`): the queries, then each
    /// segment's `[k, v, bias]`.
    fn attention_bounded(
        &mut self,
        _q: BufferId,
        _segments: &[BoundedSegment],
        _asked: &BoundedAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A flash-style attention's block part (`Session::attention_partials`).
    fn attention_partials(
        &mut self,
        _of: PartialsOperands,
        _asked: &PartialsAttention,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}
