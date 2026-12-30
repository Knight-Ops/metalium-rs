//! What an attention and a delta rule read, and what each is asked for beside its buffers.

use crate::server::BufferId;
use tt_kernels::attention::{BlockItem, Item, OnlineChain, Placement};
use tt_kernels::attention_bounded::Chain;

/// What an attention reads (`tt_kernels::attention::Operands`): the queries, the keys and values,
/// and the positions not attended.
#[derive(Copy, Clone, Debug)]
pub struct AttentionOperands<B = BufferId> {
    pub q: B,
    pub k: B,
    pub v: B,
    pub mask: B,
}

impl<B> AttentionOperands<B> {
    /// Each as `by` names it.
    pub(crate) fn renamed<C, E>(
        self,
        mut by: impl FnMut(B) -> Result<C, E>,
    ) -> Result<AttentionOperands<C>, E> {
        Ok(AttentionOperands {
            q: by(self.q)?,
            k: by(self.k)?,
            v: by(self.v)?,
            mask: by(self.mask)?,
        })
    }
}

/// What a flash-style attention's block part reads.
#[derive(Copy, Clone, Debug)]
pub struct PartialsOperands<B = BufferId> {
    pub of: AttentionOperands<B>,
    pub bias: B,
    /// The I32 buffer that names the items' blocks, and the blocks it may name.
    pub index: Option<(B, usize)>,
}

impl<B> PartialsOperands<B> {
    /// Each as `by` names it.
    pub(crate) fn renamed<C, E>(
        self,
        mut by: impl FnMut(B) -> Result<C, E>,
    ) -> Result<PartialsOperands<C>, E> {
        Ok(PartialsOperands {
            of: self.of.renamed(&mut by)?,
            bias: by(self.bias)?,
            index: match self.index {
                Some((index, bound)) => Some((by(index)?, bound)),
                None => None,
            },
        })
    }
}

/// Attention for a few query rows a key/value head (`tt_kernels::attention::Rows`).
#[derive(Clone, Debug)]
pub struct RowsAttention {
    pub items: Vec<Item>,
    pub place: Placement,
    /// `[m, d, l, dv]`.
    pub dims: [usize; 4],
    pub scale: f32,
}

/// A flash-style attention's whole rows (`tt_kernels::attention::attention_online`).
#[derive(Clone, Debug)]
pub struct OnlineAttention {
    pub chains: Vec<OnlineChain>,
    /// `[d, lb, dv]`.
    pub dims: [usize; 3],
    /// The result's rows.
    pub rows: usize,
    pub scale: f32,
}

/// Attention whose scores are bounded (`tt_kernels::attention_bounded::Bounded`).
#[derive(Clone, Debug)]
pub struct BoundedAttention {
    pub chains: Vec<Chain>,
    /// `[d, lb, dv]`.
    pub dims: [usize; 3],
    /// The result's `[rows, cols]`.
    pub out: [usize; 2],
    pub scale: f32,
}

/// A flash-style attention's block part (`tt_kernels::attention::Partials`).
#[derive(Clone, Debug)]
pub struct PartialsAttention {
    pub items: Vec<BlockItem>,
    /// `[m, d, lb, dv]`.
    pub dims: [usize; 4],
    /// `[t, stride]`: a head's query rows, and how far apart two heads' are in the result.
    pub heads: [usize; 2],
    /// The result's rows.
    pub rows: usize,
    pub scale: f32,
}

/// A delta rule's jobs, one a value head.
#[derive(Clone, Debug)]
pub struct DeltaJobs<Item> {
    pub items: Vec<Item>,
    /// The `[rows, cols]` of the heads' outputs.
    pub out: [usize; 2],
    /// A head's state, `[kd, vd]`.
    pub dims: [usize; 2],
}

/// Where a delta rule leaves the state after it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NextState {
    /// In a buffer of its own, returned after the outputs.
    Fresh,
    /// Over the state it read.
    InPlace,
}

impl NextState {
    /// `state` where it is the one written over.
    pub(crate) fn over<T>(self, state: T) -> Option<T> {
        (self == NextState::InPlace).then_some(state)
    }
}
