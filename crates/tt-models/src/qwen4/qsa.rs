//! QSA, Qwen4's sparse attention: each attention layer's indexer picks, for every query, the
//! [`Qwen4Config::indexer_budget`] keys it attends to, as groups of
//! [`Qwen4Config::indexer_compress`] tokens, plus the tokens after its last complete group.
//!
//! What `transformers`' `Qwen4ExpTextQSAIndexer` computes, for a query at visible count `c`
//! (`docs/guide/attention.md`):
//!
//! - `q`: the query's rows of `index_qk_proj` (`heads` of `dim`), each normed (`q_layernorm`,
//!   `1 + w`) and rotated at the query's position (the attention's partial RoPE, its first
//!   `rotary_dim` dimensions);
//! - the raw keys: the last `dim` columns of `index_qk_proj`, cached for every position;
//! - group `g`'s key (`g < c / compress`, the query's complete groups): the mean of raw keys
//!   `compress g ..`, normed (`k_layernorm`) and rotated at position `compress g`;
//! - group `g`'s score: `sum_h relu(q_h . k_g) / sqrt(dim)`;
//! - the selection: the `budget / compress` best-scored complete groups (all of them when there
//!   are fewer), and every token after the last complete group. The attention then skips every
//!   other key, as a mask over keys in position order, so a query's selected keys are summed as
//!   the dense attention sums them.
//!
//! Up to [`Qwen4Config::dense_limit`] tokens every group is selected, so the attention is exactly
//! dense and a pass attending to no more positions computes no selection.
//!
//! **Ties.** `transformers` takes the groups from `torch.topk`, whose choice among equal scores is
//! unspecified. Here the best groups are those scored above the `budget / compress`-th largest
//! score, then of those scored equal to it the earliest: a threshold from the scores' values
//! (identical on every backend, whatever its sort's tie order) and a running count. Scores are a
//! sum of `relu`s, so ties are mostly whole groups scored 0.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor};

use super::Qwen4Config;
use crate::chosen_keys::chosen;
use crate::nn::{linear, project, CenteredNorm};
use crate::rope::Rope;

/// One attention layer's indexer. Its parameters are the checkpoint's `self_attn.indexer.*`.
#[derive(Module, Debug)]
pub struct QsaIndexer<B: Backend> {
    /// `[hidden, (heads + 1) dim]`: the queries, then the raw key.
    pub(crate) index_qk_proj: Linear<B>,
    pub(crate) q_layernorm: CenteredNorm<B>,
    pub(crate) k_layernorm: CenteredNorm<B>,
}

impl<B: Backend> QsaIndexer<B> {
    pub(crate) fn new(cfg: &Qwen4Config, device: &B::Device) -> Self {
        assert_eq!(cfg.indexer_kv_heads, 1, "one indexer key a token");
        let m = &cfg.mixer;
        let d = cfg.indexer_dim;
        Self {
            index_qk_proj: linear(m.hidden, (cfg.indexer_heads + 1) * d, device),
            q_layernorm: CenteredNorm::new(d, m.eps, device),
            k_layernorm: CenteredNorm::new(d, m.eps, device),
        }
    }

    /// The norms' `1 + weight` made once.
    pub(crate) fn prepare(&mut self) {
        self.q_layernorm.shift();
        self.k_layernorm.shift();
    }

    /// The raw keys of `x` (`[1, t, hidden]`, the attention's input) as a cache layer stores them,
    /// `[1, 1, t, dim]` F32, and with `queries` the queries normed and rotated by `rope` (the
    /// queries' rows, the attention's table), `[1, heads, t, dim]`.
    pub(crate) fn project(
        &self,
        cfg: &Qwen4Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        queries: bool,
    ) -> (Tensor<B, 4>, Option<Tensor<B, 4>>) {
        let [n, t, _] = x.dims();
        let (heads, d) = (cfg.indexer_heads, cfg.indexer_dim);
        let qk = project(x, &self.index_qk_proj).cast(DType::F32);
        let keys = qk
            .clone()
            .slice([0..n, 0..t, heads * d..(heads + 1) * d])
            .reshape([n, 1, t, d]);
        let q = queries.then(|| {
            let q = qk
                .slice([0..n, 0..t, 0..heads * d])
                .reshape([n, t, heads, d]);
            rotate(cfg, self.q_layernorm.forward(q).swap_dims(1, 2), rope)
        });
        (keys, q)
    }

    /// Groups' keys, `[1, 1, n, dim]`: the mean of each 4 rows of `keys` (`[1, 1, 4 n, dim]`, raw
    /// keys, [`Qwen4Config::indexer_compress`] a group), normed and rotated by `rope` (`n` rows,
    /// each group's first position). A group's key is its rows' alone: pooled with the whole
    /// prefix or alone, it is the same bits.
    pub(crate) fn pool(
        &self,
        cfg: &Qwen4Config,
        keys: Tensor<B, 4>,
        rope: &Rope<B>,
    ) -> Tensor<B, 4> {
        let [_, _, rows, d] = keys.dims();
        let c = cfg.indexer_compress;
        assert_eq!(rows % c, 0, "{rows} raw keys in groups of {c}");
        let n = rows / c;
        let pooled = keys.reshape([1, n, c, d]).mean_dim(2).reshape([1, 1, n, d]);
        rotate(cfg, self.k_layernorm.forward(pooled), rope)
    }

    /// The keys of every complete group of the first `len` positions' raw keys (`keys`,
    /// `[1, 1, len, dim]`), `[1, 1, len / compress, dim]`, each rotated at its first position by
    /// rows of `table` (a rotary table of at least `len` positions, the attention's).
    pub(crate) fn pool_prefix(
        &self,
        cfg: &Qwen4Config,
        keys: Tensor<B, 4>,
        table: &Rope<B>,
    ) -> Tensor<B, 4> {
        let [_, _, len, d] = keys.dims();
        let c = cfg.indexer_compress;
        let groups = len / c;
        let device = keys.device();
        let starts = Tensor::<B, 1, Int>::arange_step(0..(groups * c) as i64, c, &device);
        let keys = keys.slice([0..1, 0..1, 0..groups * c, 0..d]);
        self.pool(cfg, keys, &table.at(starts))
    }

    /// Each group's score for each query, `sum_h relu(q_h . k_g) / sqrt(dim)`, `[t, groups]`: `q`
    /// (`[1, heads, t, dim]`, [`Self::project`]'s) against `grouped` (`[1, 1, groups, dim]`,
    /// [`Self::pool`]'s).
    pub(crate) fn scores(&self, q: Tensor<B, 4>, grouped: Tensor<B, 4>) -> Tensor<B, 2> {
        let ([_, heads, t, d], [_, _, groups, _]) = (q.dims(), grouped.dims());
        let scores = q
            .reshape([1, 1, heads * t, d])
            .matmul(grouped.swap_dims(2, 3))
            .reshape([heads, t, groups]);
        burn::tensor::activation::relu(scores)
            .sum_dim(0)
            .reshape([t, groups])
            .div_scalar((d as f64).sqrt())
    }

    /// The keys each query does not attend to, `[t, len]` (`true`: masked): `q` (`[1, heads, t, dim]`,
    /// [`Self::project`]'s) against the keys of the first `len` positions' complete groups
    /// (`grouped`, `[1, 1, len / compress, dim]`, [`Self::pool`]'s), each query seeing its first
    /// `visible[i]` positions (`[t]`). Only a query's complete groups are read: a group no query
    /// has completed may hold anything finite. The keys a query does not see are masked too, so this is
    /// the attention's whole mask.
    pub(crate) fn unselected(
        &self,
        cfg: &Qwen4Config,
        q: Tensor<B, 4>,
        grouped: Tensor<B, 4>,
        len: usize,
        visible: Tensor<B, 1, Int>,
    ) -> Tensor<B, 2, Bool> {
        let [_, _, t, _] = q.dims();
        let c = cfg.indexer_compress;
        let groups = len / c;
        let budget = cfg.indexer_budget / c;
        let device = q.device();
        assert!(groups > budget, "{len} positions: every group is selected");
        let scores = self.scores(q, grouped);
        assert_eq!(scores.dims(), [t, groups], "a key a complete group");
        let visible = visible.reshape([t, 1]);
        // On the card, where it takes the rows, one op.
        if len % c == 0 {
            if let Some(mask) = burn_tt::unselected_positions(&scores, &visible, budget, c) {
                return mask;
            }
        }
        // A query's complete groups: `g < visible / compress`. Left out: those it does not choose. Every
        // other group (its tail, or keys it does not see) is kept here.
        let limits = visible.clone().div_scalar(c as i64);
        let complete = Tensor::<B, 1, Int>::arange(0..groups as i64, &device)
            .reshape([1, groups])
            .expand([t, groups])
            .lower(limits.expand([t, groups]));
        let skip = chosen(scores, complete.clone(), budget)
            .bool_not()
            .bool_and(complete);
        let later = Tensor::<B, 1, Int>::arange(0..len as i64, &device)
            .reshape([1, len])
            .expand([t, len])
            .greater_equal(visible.expand([t, len]));
        expand_groups(skip, c, len).bool_or(later)
    }
}

/// `skipped` (`[t, groups]`, `true`: a group left out) as `[t, len]`, each group's flag on its
/// `c` positions, and `false` on the positions past the last complete group.
///
/// From [`EXPAND_ROWS`] rows, on the transposed side: the `[groups, t]` flags' rows selected by
/// `j / c` for each position `j` (one row select), then transposed back. Expanding `[t, groups]`
/// to `[t, groups, c]` instead puts `c` in a tile's columns, padded from 4 to 32: a copy eight
/// times the mask, and six ops that move it (5.8 ms a full-attention layer a 128-row chunk on the
/// card, profile `1797728200`). The same flags either way: it moves them and computes nothing.
#[doc(hidden)]
pub fn expand_groups<B: Backend>(
    skipped: Tensor<B, 2, Bool>,
    c: usize,
    len: usize,
) -> Tensor<B, 2, Bool> {
    let [t, groups] = skipped.dims();
    let device = skipped.device();
    let expanded = if t < EXPAND_ROWS {
        skipped
            .reshape([t, groups, 1])
            .expand([t, groups, c])
            .reshape([t, groups * c])
    } else {
        let by_position =
            Tensor::<B, 1, Int>::arange(0..(groups * c) as i64, &device).div_scalar(c as i64);
        skipped
            .float()
            .swap_dims(0, 1)
            .select(0, by_position)
            .swap_dims(0, 1)
            .not_equal_elem(0.0)
    };
    match len - groups * c {
        0 => expanded,
        rest => Tensor::cat(
            vec![
                expanded,
                Tensor::<B, 2, Bool>::full([t, rest], false, &device),
            ],
            1,
        ),
    }
}

/// The rows from which [`expand_groups`] selects rows on the transposed side: below it (a decode
/// step's one row) the padded expand is small.
const EXPAND_ROWS: usize = 32;

/// `x` (`[n, heads, t, dim]`) with its first `rotary_dim` dimensions rotated by `rope`.
fn rotate<B: Backend>(cfg: &Qwen4Config, x: Tensor<B, 4>, rope: &Rope<B>) -> Tensor<B, 4> {
    let [n, h, t, d] = x.dims();
    let r = cfg.mixer.rotary_dim;
    if r == d {
        return rope.apply(x);
    }
    let rotated = rope.apply(x.clone().slice([0..n, 0..h, 0..t, 0..r]));
    let passed = x.slice([0..n, 0..h, 0..t, r..d]);
    Tensor::cat(vec![rotated, passed], 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    /// `expand_groups` gives the padded expand's flags exactly, both sides of `EXPAND_ROWS`, at
    /// lengths that are and are not whole groups, and group counts that are not a multiple of 32.
    #[test]
    fn the_row_select_expand_is_the_padded_expand() {
        use burn::tensor::Distribution;
        use burn_flex::{Flex, FlexDevice};
        let dev = FlexDevice;
        for (t, groups, c, rest) in [
            (1, 37, 4, 0),
            (40, 37, 4, 3),
            (128, 2080, 4, 0),
            (64, 50, 4, 1),
        ] {
            let len = groups * c + rest;
            let skipped =
                Tensor::<Flex, 2>::random([t, groups], Distribution::Uniform(0.0, 1.0), &dev)
                    .greater_elem(0.5);
            let want = {
                let e = skipped
                    .clone()
                    .reshape([t, groups, 1])
                    .expand([t, groups, c])
                    .reshape([t, groups * c]);
                match rest {
                    0 => e,
                    r => Tensor::cat(
                        vec![e, Tensor::<Flex, 2, Bool>::full([t, r], false, &dev)],
                        1,
                    ),
                }
            };
            let got = expand_groups(skipped, c, len);
            assert_eq!(
                got.into_data().to_vec::<bool>().unwrap(),
                want.into_data().to_vec::<bool>().unwrap(),
                "t {t}, groups {groups}, rest {rest}"
            );
        }
    }

    /// Negative control: a group's flag moved one position over is caught.
    #[test]
    fn a_shifted_flag_is_not_the_expand() {
        use burn_flex::{Flex, FlexDevice};
        let dev = FlexDevice;
        let (t, groups, c) = (40, 37, 4);
        let mut flags = vec![false; t * groups];
        flags[5] = true;
        let skipped = Tensor::<Flex, 2, Bool>::from_data(TensorData::new(flags, [t, groups]), &dev);
        let got = expand_groups(skipped, c, groups * c)
            .into_data()
            .to_vec::<bool>()
            .unwrap();
        assert!(got[5 * c..6 * c].iter().all(|&x| x), "group 5's positions");
        assert!(!got[5 * c + c], "the position after group 5 is not skipped");
        assert!(
            !got[5 * c - 1],
            "the position before group 5 is not skipped"
        );
    }
}
