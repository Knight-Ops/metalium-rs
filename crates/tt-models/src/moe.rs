//! Mixture-of-experts routing, for any model: which `k` experts each token reads and with what
//! weight. A router finds the ids once ([`top_k_ids`]) and hands them, with their weights, to the
//! experts ([`Routing`]); the routed form reads only those experts, the dense form (every expert,
//! the unrouted weighted zero) takes [`Routing::dense`].

use burn::tensor::{backend::Backend, DType, IndexingUpdateOp, Int, Tensor};

/// A router's choice for `t` tokens: each token's `k` experts, their ids ascending (`[t, k]`, I32),
/// and each one's weight (`[t, k]`, F32, column `j` the weight of `ids[.., j]`), of `experts`.
#[derive(Clone, Debug)]
pub struct Routing<B: Backend> {
    /// `[t, k]`: each token's experts, ascending.
    pub ids: Tensor<B, 2, Int>,
    /// `[t, k]`: the weight of each of `ids`.
    pub weights: Tensor<B, 2>,
    /// How many experts the ids choose from.
    pub experts: usize,
}

impl<B: Backend> Routing<B> {
    /// Tokens routed.
    pub fn tokens(&self) -> usize {
        self.weights.dims()[0]
    }

    /// Experts a token.
    pub fn k(&self) -> usize {
        self.weights.dims()[1]
    }

    /// The weights as `[t, experts]`, zero for every expert a token is not routed to: what the
    /// dense form multiplies each expert's output by. Each routed weight is added to an exact zero,
    /// so it is the same value. (On the card Burn's `scatter` composes one op an index: for gates
    /// and the dense form, not a routed step.)
    pub fn dense(&self) -> Tensor<B, 2> {
        let device = self.weights.device();
        Tensor::<B, 2>::zeros([self.tokens(), self.experts], (&device, DType::F32)).scatter(
            1,
            self.ids.clone(),
            self.weights.clone().cast(DType::F32),
            IndexingUpdateOp::Add,
        )
    }
}

/// Each row's `k` largest of `x` (`[t, n]`), their indices ascending (`[t, k]`): on the card one op
/// (`burn_tt::top_k_ids`: a stable descending sort's first `k`, `-0` equal to `+0`, every NaN above
/// every number); elsewhere the backend's descending sort's first `k`, sorted (burn-flex's argsort
/// leaves the order of equal values open).
pub fn top_k_ids<B: Backend>(x: Tensor<B, 2>, k: usize) -> Tensor<B, 2, Int> {
    if let Some(ids) = burn_tt::top_k_ids(&x, k) {
        return ids;
    }
    let (_, idx) = x.sort_descending_with_indices(1);
    idx.narrow(1, 0, k).sort(1)
}
