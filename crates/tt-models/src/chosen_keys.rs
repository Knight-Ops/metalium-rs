//! One query's attention to the best few blocks of a long cache: the chosen blocks' rows gathered
//! into a short cache of their own, which any attention then reads
//! (`docs/adr/0009-sparse-attention-gathers-its-chosen-keys.md`; how a model takes it up,
//! `docs/learnings/sparse-attention.md`).
//!
//! A model that attends sparsely scores its cache's blocks (of 2, 4, 8 or 16 positions) in its own
//! way. The rest is here, and the same for all of them:
//! - [`ChosenKeys::new`], once a step: what the step's position fixes for every layer;
//! - [`ChosenKeys::choose`], a layer: the ids of the `k` best-scored of the blocks the query sees
//!   whole, and of the block it stands in;
//! - [`ChosenKeys::gather`], a cache: those blocks' rows, `[1, kv_heads, rows, head_dim]`;
//! - [`ChosenKeys::skip`]: which of those rows the query does not attend to.
//!
//! Only the scores grow with the cache. What the attention reads is [`ChosenKeys::rows`] rows,
//! whatever the cache's length, and nothing here has a longest cache.
//!
//! **Order.** The chosen blocks keep their order in the cache, and the block the query stands in
//! comes last, so the attention sums the keys a mask over the whole cache would leave it, in the
//! order it would.
//!
//! **One query.** A prompt chunk's rows each choose their own blocks: `t` queries would gather `t`
//! short caches, more than the one long cache they share once `t` rows exceed its length over
//! [`ChosenKeys::rows`]. A chunk masks the cache instead ([`chosen`], or `burn_tt::leave_out`).

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, Int, Tensor};

use crate::kv_cache::CacheLayout;

/// The rows of a tile: the gathered rows are whole ones.
const TILE: usize = 32;

/// The widest axis a backend's sort is asked to take ([`kth_largest`]): the card's
/// (`tt_kernels::sfpu::sort::MAX_AXIS`).
const SORT_AXIS: usize = 1024;

/// What one step's query fixes of its choice in every layer ([module](self)).
#[derive(Clone, Debug)]
pub struct ChosenKeys<B: Backend> {
    /// The positions of a block.
    block: usize,
    /// The blocks of the cache's prefix the query may see.
    blocks: usize,
    /// How many of those it sees whole it keeps.
    k: usize,
    /// How many it sees whole, `[1, 1]`.
    whole: Tensor<B, 2, Int>,
    /// The block it stands in, `[tails]`: once, then again to a whole tile of rows, all skipped.
    tail: Tensor<B, 1, Int>,
    skip: Tensor<B, 4, Bool>,
}

impl<B: Backend> ChosenKeys<B> {
    /// For a query that sees a cache's first `visible` positions (`[1]`, 1 to `len`): the `k` best of
    /// its whole blocks of `block` positions, `len` a multiple of `block` and more than `k` of them.
    pub fn new(visible: Tensor<B, 1, Int>, len: usize, block: usize, k: usize) -> Self {
        assert_eq!(visible.dims(), [1], "one query");
        assert!(
            TILE % block == 0 && len % block == 0 && len / block > k && k > 0,
            "{k} blocks of {block} of {len} positions"
        );
        let blocks = len / block;
        let device = visible.device();
        let whole = visible.clone().div_scalar(block as i64);
        // The query's own block, and as many more as end a tile.
        let (chosen, rows) = (k * block, ((k + 1) * block).next_multiple_of(TILE));
        let tails = rows / block - k;
        // A place past the whole blocks holds block 0; the query's own block may be past the last,
        // where it has just filled one: then none of its rows are seen either.
        let tail = whole.clone().clamp_max(blocks as i64 - 1).expand([tails]);
        let seen = whole.clone().mul_scalar(block as i64);
        let partial = visible - seen.clone();
        let bound = Tensor::cat(
            vec![seen.expand([chosen]), partial.expand([rows - chosen])],
            0,
        );
        let at: Vec<i32> = (0..chosen)
            .chain(0..rows - chosen)
            .map(|i| i as i32)
            .collect();
        let skip = Tensor::<B, 1, Int>::from_ints(at.as_slice(), &device).greater_equal(bound);
        Self {
            block,
            blocks,
            k,
            whole: whole.reshape([1, 1]),
            tail,
            skip: skip.reshape([1, 1, 1, rows]),
        }
    }

    /// The rows a gather makes: `k` blocks and the query's own, to a whole tile.
    pub fn rows(&self) -> usize {
        self.skip.dims()[3]
    }

    /// The gathered rows the query does not attend to, `[1, 1, 1, rows]` (`true`: skipped): the
    /// places of a query with fewer than `k` whole blocks, its own block's later positions, and the
    /// rows that end the tile.
    pub fn skip(&self) -> &Tensor<B, 4, Bool> {
        &self.skip
    }

    /// The blocks a query with `scores` (`[1, blocks]`, higher is better) attends to, `[rows /
    /// block]`: the `k` best of its whole blocks, of equals the earliest, in the cache's order, then
    /// its own. Scores of the blocks it does not see whole are not read.
    pub fn choose(&self, scores: Tensor<B, 2>) -> Tensor<B, 1, Int> {
        assert_eq!(scores.dims(), [1, self.blocks], "a score a block");
        let ids = burn_tt::wide_top_k_ids(&scores, &self.whole, self.k)
            .unwrap_or_else(|| best_ids(scores, self.whole.clone(), self.k));
        Tensor::cat(vec![ids.reshape([self.k]), self.tail.clone()], 0)
    }

    /// The rows of `cache` (a layer's keys or values, `[1, kv_heads, max_len, head_dim]` or
    /// `[1, 1, max_len, kv_heads head_dim]` as `layout` says) in the blocks `ids`
    /// ([`Self::choose`]), as attention reads them: `[1, kv_heads, rows, head_dim]`.
    pub fn gather(
        &self,
        layout: CacheLayout,
        cache: Tensor<B, 4>,
        ids: &Tensor<B, 1, Int>,
    ) -> Tensor<B, 4> {
        let ([n, _, max_len, _], (kv, d)) = (cache.dims(), layout.heads());
        assert!(
            n == 1 && max_len % self.block == 0,
            "one sequence, whole blocks"
        );
        let rows = self.rows();
        match layout {
            CacheLayout::PositionMajor { .. } => self
                .select(cache.reshape([max_len, kv * d]), ids.clone())
                .reshape([1, rows, kv, d])
                .swap_dims(1, 2),
            // Head `h`'s blocks are `h max_len / block` on.
            CacheLayout::HeadMajor { .. } => {
                let of_head = |h: usize| ids.clone().add_scalar((h * max_len / self.block) as i64);
                let ids = Tensor::cat((0..kv).map(of_head).collect(), 0);
                self.select(cache.reshape([kv * max_len, d]), ids)
                    .reshape([1, kv, rows, d])
            }
        }
    }

    fn select(&self, table: Tensor<B, 2>, ids: Tensor<B, 1, Int>) -> Tensor<B, 2> {
        burn_tt::select_blocks(&table, &ids, self.block)
            .unwrap_or_else(|| table.select(0, burn_tt::block_rows(ids, self.block)))
    }
}

/// `burn_tt::wide_top_k_ids` in Burn's operations: the ids of each row's `k` best of its first
/// `limits[r]` (`[t, 1]`) `scores` (`[t, n]`, `n > k`), ascending, then 0.
fn best_ids<B: Backend>(
    scores: Tensor<B, 2>,
    limits: Tensor<B, 2, Int>,
    k: usize,
) -> Tensor<B, 2, Int> {
    let [t, n] = scores.dims();
    let places = Tensor::<B, 1, Int>::arange(0..n as i64, &scores.device())
        .reshape([1, n])
        .expand([t, n]);
    let counts = places.clone().lower(limits.expand([t, n]));
    let chosen = chosen(scores, counts, k);
    // The places not chosen sort after every one that is.
    let ids = places
        .mask_fill(chosen.bool_not(), n as i64)
        .sort(1)
        .slice([0..t, 0..k]);
    let none = ids.clone().equal_elem(n as i64);
    ids.mask_fill(none, 0)
}

/// Each row's chosen blocks (`[t, n]`): of its `counts` ones, the `k` best by `scores` (`[t, n]`),
/// all of them where there are no more; of blocks scored equal to the `k`-th best, the earliest.
pub(crate) fn chosen<B: Backend>(
    scores: Tensor<B, 2>,
    counts: Tensor<B, 2, Bool>,
    k: usize,
) -> Tensor<B, 2, Bool> {
    let [t, n] = scores.dims();
    // Blocks that do not count score below, or as low as, every one that does.
    let scores = scores.mask_fill(counts.clone().bool_not(), f32::NEG_INFINITY);
    let threshold = kth_largest(scores.clone(), k).expand([t, n]);
    let above = scores.clone().greater(threshold.clone());
    let tied = scores.equal(threshold).bool_and(counts.clone());
    let room = above
        .clone()
        .float()
        .sum_dim(1)
        .neg()
        .add_scalar(k as f64)
        .expand([t, n]);
    let earliest = tied
        .clone()
        .float()
        .cumsum(1)
        .lower_equal(room)
        .bool_and(tied);
    above.bool_or(earliest).bool_and(counts)
}

/// Each row's `k`-th largest value of `x` (`[t, n]`, `n >= k`), `[t, 1]`: a descending sort's
/// `k`-th value, which is its values' alone (any sort's tie order gives it). Rows wider than
/// [`SORT_AXIS`] keep the `k` largest of each part of that width first, which hold the row's
/// `k` largest.
pub(crate) fn kth_largest<B: Backend>(x: Tensor<B, 2>, k: usize) -> Tensor<B, 2> {
    let [t, n] = x.dims();
    assert!(k >= 1 && k <= n && k <= SORT_AXIS, "the {k}-th of {n}");
    let mut x = x;
    let mut n = n;
    while n > SORT_AXIS {
        let parts: Vec<Tensor<B, 2>> = (0..n)
            .step_by(SORT_AXIS)
            .map(|from| {
                let part = x.clone().slice([0..t, from..(from + SORT_AXIS).min(n)]);
                let width = part.dims()[1];
                match width > k {
                    true => part.topk(k, 1),
                    false => part,
                }
            })
            .collect();
        x = Tensor::cat(parts, 1);
        n = x.dims()[1];
    }
    x.topk(k, 1).slice([0..t, k - 1..k])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::activation::softmax;
    use burn::tensor::{Distribution, TensorData};
    use burn_flex::{Flex, FlexDevice};

    type F = Flex;
    const D: FlexDevice = FlexDevice;

    /// The blocks a plain choice takes: the whole ones by score, then by index, the first `k`.
    fn best(scores: &[f32], whole: usize, k: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..whole).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(k);
        order.sort_unstable();
        order
    }

    /// For both cache layouts, block sizes and every kind of position -- fewer whole blocks than are
    /// kept, exactly as many, more, a block just filled, the cache full -- the rows a query attends
    /// to are the chosen blocks' and its own block's up to itself, in the cache's order.
    #[test]
    fn the_rows_attended_to_are_the_chosen_blocks_and_the_query_s_own() {
        let (kv, d, max_len) = (2usize, 32usize, 192usize);
        for (block, k, len) in [
            (4usize, 6usize, 128usize),
            (8, 3, 192),
            (4, 7, 64),
            (16, 2, 192),
        ] {
            let blocks = len / block;
            // Scores of both signs that tie often.
            let scores: Vec<f32> = (0..blocks).map(|i| (i * 7 % 5) as f32 - 2.0).collect();
            for visible in [1, block - 1, block, k * block, k * block + 1, len - 1, len] {
                let step = ChosenKeys::new(
                    Tensor::<F, 1, Int>::from_ints([visible as i32], &D),
                    len,
                    block,
                    k,
                );
                let ids = step.choose(Tensor::<F, 2>::from_data(
                    TensorData::new(scores.clone(), [1, blocks]),
                    &D,
                ));
                let whole = visible / block;
                let mut want: Vec<usize> = best(&scores, whole, k)
                    .into_iter()
                    .flat_map(|b| b * block..(b + 1) * block)
                    .collect();
                want.extend(whole * block..visible);
                let skip = step.skip().clone().into_data().to_vec::<bool>().unwrap();
                for layout in [
                    CacheLayout::PositionMajor {
                        kv_heads: kv,
                        head_dim: d,
                    },
                    CacheLayout::HeadMajor {
                        kv_heads: kv,
                        head_dim: d,
                    },
                ] {
                    // Every datum names its head and position.
                    let cache = Tensor::<F, 1, Int>::arange(0..(kv * max_len) as i64, &D)
                        .float()
                        .reshape([1, kv, max_len, 1])
                        .expand([1, kv, max_len, d]);
                    let cache = match layout {
                        CacheLayout::HeadMajor { .. } => cache,
                        _ => cache.swap_dims(1, 2).reshape([1, 1, max_len, kv * d]),
                    };
                    let got = step.gather(layout, cache, &ids);
                    assert_eq!(got.dims(), [1, kv, step.rows(), d]);
                    assert_eq!(step.rows() % TILE, 0);
                    let got = got.into_data().to_vec::<f32>().unwrap();
                    for h in 0..kv {
                        let seen: Vec<usize> = (0..step.rows())
                            .filter(|&r| !skip[r])
                            .map(|r| got[(h * step.rows() + r) * d + d - 1] as usize)
                            .collect();
                        let want: Vec<usize> = want.iter().map(|p| h * max_len + p).collect();
                        assert_eq!(seen, want, "{layout:?} {block} {k} {visible}");
                    }
                }
            }
        }
    }

    /// Attention over the gathered rows is attention over the whole cache under the mask, to F32
    /// rounding (a sum of the same terms, the zeros between them left out). Control: another
    /// choice's rows are not.
    #[test]
    fn attention_to_the_gathered_rows_is_the_masked_attention() {
        let (kv, d, len, block, k) = (2usize, 32usize, 256usize, 4usize, 9usize);
        let layout = CacheLayout::HeadMajor {
            kv_heads: kv,
            head_dim: d,
        };
        let random =
            |shape: [usize; 4]| Tensor::<F, 4>::random(shape, Distribution::Uniform(-1.0, 1.0), &D);
        let (q, keys, values) = (
            random([1, kv, 1, d]),
            random([1, kv, len, d]),
            random([1, kv, len, d]),
        );
        let visible = 203usize;
        let scores: Vec<f32> = (0..len / block).map(|i| (i * 29 % 64) as f32).collect();
        let attend = |k: Tensor<F, 4>, v: Tensor<F, 4>, skip: Tensor<F, 4, Bool>| {
            let [_, kv, n, _] = k.dims();
            let s = q
                .clone()
                .matmul(k.swap_dims(2, 3))
                .mask_fill(skip.expand([1, kv, 1, n]), f32::NEG_INFINITY);
            softmax(s, 3).matmul(v).into_data().to_vec::<f32>().unwrap()
        };
        let mut keep: Vec<bool> = vec![false; len];
        for b in best(&scores, visible / block, k) {
            keep[b * block..(b + 1) * block].fill(true);
        }
        keep[visible / block * block..visible].fill(true);
        let skip: Vec<bool> = keep.iter().map(|k| !k).collect();
        let skip = Tensor::<F, 4, Bool>::from_data(TensorData::new(skip, [1, 1, 1, len]), &D);
        let whole = attend(keys.clone(), values.clone(), skip);
        let gathered = |scores: Vec<f32>| {
            let visible = Tensor::<F, 1, Int>::from_ints([visible as i32], &D);
            let step = ChosenKeys::new(visible, len, block, k);
            let scores = TensorData::new(scores, [1, len / block]);
            let ids = step.choose(Tensor::<F, 2>::from_data(scores, &D));
            let [a, b] = [&keys, &values].map(|c| step.gather(layout, c.clone(), &ids));
            attend(a, b, step.skip().clone())
        };
        // A softmax-weighted mean of values within 1, its weights and its sum each some 40 terms:
        // 64 roundings of at most 2^-24 of terms that add up to at most 1, twice over.
        let bound = 2.0 * 64.0 * 2f32.powi(-24) * 2.0;
        let far = |a: &[f32]| {
            let each = a.iter().zip(&whole).map(|(a, b)| (a - b).abs());
            each.fold(0.0, f32::max)
        };
        assert!(far(&gathered(scores.clone())) <= bound);
        let other = scores.iter().map(|s| -s).collect();
        assert!(far(&gathered(other)) > 1000.0 * bound, "the control");
    }

    /// The choice against a plain one: complete groups ordered by score, then by index, the first
    /// `budget` taken. Scores on a coarse grid tie often (many at 0, as `relu`s make them), rows
    /// see from no complete group to all of them, and some are wider than one sort.
    #[test]
    fn the_chosen_groups_are_the_best_and_of_ties_the_earliest() {
        let device = Default::default();
        let budget = 6;
        for groups in [8usize, 40, 1100] {
            let t = 9;
            let mut state = 12345u64;
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as usize
            };
            let scores: Vec<f32> = (0..t * groups)
                .map(|_| (next() % 5).saturating_sub(2) as f32 * 0.5)
                .collect();
            let visible: Vec<usize> = (0..t).map(|i| i * groups / (t - 1)).collect();
            let complete: Vec<bool> = (0..t * groups)
                .map(|x| x % groups < visible[x / groups])
                .collect();
            let got = chosen(
                Tensor::<F, 2>::from_data(TensorData::new(scores.clone(), [t, groups]), &device),
                Tensor::<F, 2, Bool>::from_data(
                    TensorData::new(complete.clone(), [t, groups]),
                    &device,
                ),
                budget,
            )
            .into_data()
            .to_vec::<bool>()
            .unwrap();
            for i in 0..t {
                let mut order: Vec<usize> = (0..visible[i]).collect();
                order.sort_by(|&a, &b| {
                    scores[i * groups + b]
                        .total_cmp(&scores[i * groups + a])
                        .then(a.cmp(&b))
                });
                let mut want = vec![false; groups];
                for &g in order.iter().take(budget) {
                    want[g] = true;
                }
                assert_eq!(
                    &got[i * groups..(i + 1) * groups],
                    &want[..],
                    "{groups} groups, row {i}"
                );
            }
        }
    }

    #[test]
    fn the_kth_largest_is_the_sorts_past_one_sort_s_width() {
        let device = Default::default();
        let n = 2500;
        // A permutation of 0..n, with every tenth value repeated: ties across the parts.
        let row: Vec<f32> = (0..n).map(|i| ((i * 7919) % n / 10 * 10) as f32).collect();
        let x = Tensor::<F, 2>::from_data(TensorData::new(row.clone(), [1, n]), &device);
        for k in [1, 512, 1000] {
            let mut sorted = row.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let got = kth_largest(x.clone(), k)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(got, vec![sorted[k - 1]], "k = {k}");
        }
    }
}
