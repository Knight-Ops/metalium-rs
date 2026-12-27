//! Mixture-of-experts routing, for any model: which `k` experts each token reads and with what
//! weight. A router finds the ids once ([`top_k_ids`]) and hands them, with their weights, to the
//! experts ([`Routing`]); the routed form reads only those experts, the dense form (every expert,
//! the unrouted weighted zero) takes [`Routing::dense`].

use burn_tt::storage::RowSource;
use burn_tt::Zeros;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use burn::module::{Module, Param};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{backend::Backend, DType, IndexingUpdateOp, Int, Tensor, TensorData};
use rayon::prelude::*;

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

/// Sigmoid routing with a selection bias (DeepSeek-V3's, Inkling's): the scores
/// `sigmoid(x weight)` in F32 (`x` `[t, hidden]`, `weight` `[hidden, experts]`), each token's
/// top `k` by `score + bias` (the bias chooses experts, it does not weight them; [`top_k_ids`],
/// found once), each weighted by its unbiased score normalised over the `k` (summed in ascending
/// expert order, `+ 1e-20`) and scaled by `scale`, as `transformers` gathers and normalises them.
///
/// The logits are F32, as the reference's (its gate is kept in F32): on the card each a column of
/// F32 products summed on the SFPU in Flex's order, not the Matrix Unit's product, whose TF32
/// operands move a logit by about `2^-11` of its size, enough to swap the k-th expert for the next
/// where their scores are that close.
pub fn sigmoid_routing<B: Backend>(
    x: Tensor<B, 2>,
    weight: Tensor<B, 2>,
    bias: Tensor<B, 1>,
    k: usize,
    scale: f64,
) -> Routing<B> {
    let [t, h] = x.dims();
    let experts = weight.dims()[1];
    let weight = weight.cast(DType::F32); // [hidden, experts]
    let x = x.cast(DType::F32);
    // Every row's logits as one op on the card where it takes them (`burn_tt::row_products`, bit
    // for bit this composition), else a row at a time: an op a row a layer visit otherwise.
    let logits = burn_tt::row_products(&x, &weight).unwrap_or_else(|| {
        Tensor::cat(
            (0..t)
                .map(|i| (x.clone().narrow(0, i, 1).reshape([h, 1]) * weight.clone()).sum_dim(0))
                .collect(),
            0,
        )
    });
    let scores = burn::tensor::activation::sigmoid(logits);
    let chosen = scores.clone() + bias.cast(DType::F32).unsqueeze::<2>();
    // The choice and its weights as one op where the backend has it, bit for bit these.
    if let Some((ids, weights)) =
        burn_tt::top_k_pick_normalize(&chosen, &scores, k, Some(1e-20), Some(scale))
    {
        return Routing {
            ids,
            weights,
            experts,
        };
    }
    let ids = top_k_ids(chosen, k);
    let picked = scores.gather(1, ids.clone());
    let sum = picked.clone().sum_dim(1).add_scalar(1e-20);
    Routing {
        ids,
        weights: (picked / sum).mul_scalar(scale),
        experts,
    }
}

/// Softmax routing (`Qwen4MoeTextTopKRouter`, and Qwen3's MoE): the probabilities
/// `softmax(logits)` over the experts in F32, each token's `k` most probable experts
/// ([`top_k_ids`]), and their probabilities, renormalised to sum to one when `renormalize`
/// (`norm_topk_prob`). `logits` is `[t, experts]`.
pub fn softmax_routing<B: Backend>(
    logits: Tensor<B, 2>,
    k: usize,
    renormalize: bool,
) -> Routing<B> {
    let experts = logits.dims()[1];
    let probs = softmax(logits.cast(DType::F32), 1);
    if renormalize {
        // The choice and its renormalised picks as one op where the backend has it.
        if let Some((ids, weights)) = burn_tt::top_k_pick_normalize(&probs, &probs, k, None, None) {
            return Routing {
                ids,
                weights,
                experts,
            };
        }
    }
    let ids = top_k_ids(probs.clone(), k);
    let picked = probs.gather(1, ids.clone());
    let weights = match renormalize {
        true => picked.clone() / picked.sum_dim(1),
        false => picked,
    };
    Routing {
        ids,
        weights,
        experts,
    }
}

/// One expert's three matrices in F32, row-major, as a product's right operand: `gate` and `up`
/// `[hidden, ff]`, `down` `[ff, hidden]`.
#[derive(Debug)]
pub struct ExpertWeights {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// The SwiGLU expert activation, `silu(gate) * up` (Qwen's experts).
pub fn swiglu<B: Backend>(gate: Tensor<B, 2>, up: Tensor<B, 2>) -> Tensor<B, 2> {
    silu(gate) * up
}

/// The routed experts' output `[t, hidden]` for `x` (`[t, hidden]`), each expert fetched from a
/// host bank (`fetch(id)`) only when a token is routed to it. Expert by expert in ascending id, its
/// tokens' rows go through its three products, `act(x gate, x up) w @ down`, added to theirs: a
/// token's output is its experts' contributions summed in ascending expert order, as
/// `transformers`' expert loop sums them. Reads the routing back to the host: for a backend
/// whose tensors are there (the burn-flex oracle).
pub fn bank_experts<B: Backend>(
    x: Tensor<B, 2>,
    routing: &Routing<B>,
    ff: usize,
    fetch: &(dyn Fn(usize) -> Arc<ExpertWeights> + Sync),
    act: &dyn Fn(Tensor<B, 2>, Tensor<B, 2>) -> Tensor<B, 2>,
) -> Tensor<B, 2> {
    let [t, h] = x.dims();
    let e = routing.experts;
    let device = x.device();
    let weights = routing
        .dense()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();
    let wanted: Vec<usize> = (0..e)
        .filter(|&j| (0..t).any(|i| weights[i * e + j] != 0.0))
        .collect();
    let fetched: HashMap<usize, Arc<ExpertWeights>> =
        wanted.par_iter().map(|&j| (j, fetch(j))).collect();
    let m = |v: &[f32], r: usize, c: usize| {
        Tensor::<B, 2>::from_data(TensorData::new(v.to_vec(), [r, c]), &device)
    };
    let x = x.cast(DType::F32);
    let mut out = Tensor::<B, 2>::zeros([t, h], (&device, DType::F32));
    for &j in &wanted {
        let tokens: Vec<i64> = (0..t as i64)
            .filter(|&i| weights[i as usize * e + j] != 0.0)
            .collect();
        let scale: Vec<f32> = tokens
            .iter()
            .map(|&i| weights[i as usize * e + j])
            .collect();
        let n = tokens.len();
        let idx = Tensor::<B, 1, Int>::from_data(TensorData::new(tokens, [n]), &device);
        let ex = &fetched[&j];
        let xj = x.clone().select(0, idx.clone());
        let a = act(
            xj.clone().matmul(m(&ex.gate, h, ff)),
            xj.matmul(m(&ex.up, h, ff)),
        );
        let contribution = (a * m(&scale, n, 1)).matmul(m(&ex.down, ff, h));
        out = out.select_assign(0, idx, contribution, IndexingUpdateOp::Add);
    }
    out
}

/// How a layer's experts lie in its dense matrices ([`DenseExperts`]): `experts` experts of `ff`
/// columns each (rows, for `down`), in expert order, with zero blocks where `zeros` says. With
/// [`Zeros::Halves`] (`[E0..h, Z, Eh..2h, Z]`) two cards deal them by expert
/// (`burn_tt::tp::place_experts`), an id a card does not hold reading its zero block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLayout {
    pub experts: usize,
    pub ff: usize,
    pub zeros: Zeros,
}

impl ExpertLayout {
    /// The runs of experts that a zero block closes, and the experts of each.
    fn closed(&self) -> (usize, usize) {
        match self.zeros {
            Zeros::None => (0, self.experts),
            Zeros::Last => (1, self.experts),
            Zeros::Halves => (2, self.experts / 2),
        }
    }

    /// The expert blocks of the matrices: the experts and the zero blocks.
    pub fn blocks(&self) -> usize {
        self.experts + self.closed().0
    }

    fn halves(&self) -> bool {
        self.zeros == Zeros::Halves
    }

    /// `v`, a `[rows, cols]` row-major matrix of the experts' blocks along `dim` (1: `gate`/`up`'s
    /// columns, 0: `down`'s rows), laid out with the zero blocks. Unchanged without them.
    pub fn lay_out(&self, v: Vec<f32>, rows: usize, cols: usize, dim: usize) -> Vec<f32> {
        let (runs, held) = self.closed();
        if runs == 0 {
            return v;
        }
        let span = burn_tt::startup::span(burn_tt::startup::Stage::HostCopy);
        span.bytes((v.len() * 4) as u64);
        use rayon::prelude::*;
        let (ff, run) = (self.ff, held * self.ff);
        // Copied in parallel into a zeroed result (the zero blocks are its pages as allocated).
        match dim {
            0 => {
                let row = cols;
                let mut out = vec![0f32; (rows + runs * ff) * row];
                for h in 0..runs {
                    let to = &mut out[h * (run + ff) * row..][..run * row];
                    let from = &v[h * run * row..][..run * row];
                    to.par_chunks_mut(1 << 16)
                        .zip(from.par_chunks(1 << 16))
                        .for_each(|(t, f)| t.copy_from_slice(f));
                }
                out
            }
            _ => {
                let width = cols + runs * ff;
                let mut out = vec![0f32; rows * width];
                out.par_chunks_mut(width)
                    .zip(v.par_chunks(cols))
                    .for_each(|(o, r)| {
                        for h in 0..runs {
                            o[h * (run + ff)..][..run].copy_from_slice(&r[h * run..][..run]);
                        }
                    });
                out
            }
        }
    }
}

/// [`ExpertLayout::lay_out`] of a matrix given by the block: `inner` with the layout's zero blocks along `dim`.
pub struct LaidOut<S> {
    pub layout: ExpertLayout,
    pub inner: S,
    pub dim: usize,
}

impl<S: RowSource> RowSource for LaidOut<S> {
    fn shape(&self) -> [usize; 2] {
        let mut shape = self.inner.shape();
        shape[self.dim] = self.layout.blocks() * self.layout.ff;
        shape
    }

    fn fill(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [f32], stride: usize) {
        let (runs, held) = self.layout.closed();
        let along = if self.dim == 0 { &rows } else { &cols };
        if runs == 0 {
            return self.inner.fill(rows, cols, out, stride);
        }
        // Each `run` positions of experts are followed by `ff` of zeros.
        let run = held * self.layout.ff;
        let period = run + self.layout.ff;
        let (start, end) = (along.start, along.end);
        let mut at = start;
        while at < end {
            let (h, within) = (at / period, at % period);
            let zeros = within >= run;
            let until = (h * period + if zeros { period } else { run }).min(end);
            let (r, c, to) = match self.dim {
                0 => (at..until, cols.clone(), (at - start) * stride),
                _ => (rows.clone(), at..until, at - start),
            };
            let out = &mut out[to..];
            if zeros {
                for k in 0..r.len() {
                    out[k * stride..][..c.len()].fill(0.0);
                }
            } else {
                // The same block of `inner`, which has none of the `h` zero blocks before it.
                let back = h * self.layout.ff;
                let (r, c) = match self.dim {
                    0 => (r.start - back..r.end - back, c),
                    _ => (r, c.start - back..c.end - back),
                };
                self.inner.fill(r, c, out, stride);
            }
            at = until;
        }
    }
}

/// A chunk of `n` experts as three dense matrices: `gate` and `up` `[hidden, n ff]` (expert `i`'s
/// columns `i ff..`), `down` `[n ff, hidden]`, in an [`ExpertLayout`]. What the card computes a
/// layer's experts with: the routed form ([`routed_experts`]) reads only the chosen experts'
/// blocks of them, the dense form ([`dense_experts`]) all of them.
#[derive(Module, Debug)]
pub struct DenseExperts<B: Backend> {
    pub(crate) gate: Param<Tensor<B, 2>>,
    pub(crate) up: Param<Tensor<B, 2>>,
    pub(crate) down: Param<Tensor<B, 2>>,
}

impl<B: Backend> DenseExperts<B> {
    pub fn new(gate: Tensor<B, 2>, up: Tensor<B, 2>, down: Tensor<B, 2>) -> Self {
        Self {
            gate: Param::from_tensor(gate),
            up: Param::from_tensor(up),
            down: Param::from_tensor(down),
        }
    }

    /// Every matrix, for a caller that stores or places them.
    pub fn matrices_mut(&mut self) -> [&mut Param<Tensor<B, 2>>; 3] {
        [&mut self.gate, &mut self.up, &mut self.down]
    }

    pub fn matrices(&self) -> [&Param<Tensor<B, 2>>; 3] {
        [&self.gate, &self.up, &self.down]
    }
}

/// The dense form of the experts' output `[t, hidden]` for `x` (`[t, hidden]`): every expert of
/// `chunks` computed, `act(x gate, x up)` weighted by [`Routing::dense`] (zero for an expert a
/// token is not routed to, and for the zero blocks), then `down`: the sum over the
/// experts' rows in ascending expert order, an unrouted expert adding exact zeros. A product's `a`
/// is cast to BF16 where its stored weight is BF16.
pub fn dense_experts<B: Backend>(
    layout: ExpertLayout,
    chunks: &[DenseExperts<B>],
    x: Tensor<B, 2>,
    routing: &Routing<B>,
    act: &dyn Fn(Tensor<B, 2>, Tensor<B, 2>) -> Tensor<B, 2>,
) -> Tensor<B, 2> {
    let [t, _] = x.dims();
    let (e, ff) = (layout.experts, layout.ff);
    let product = |a: Tensor<B, 2>, b: &Param<Tensor<B, 2>>| {
        let weight = b.val();
        let wdt = weight.dtype();
        let a = if a.dtype() == wdt || wdt != DType::BF16 {
            a
        } else {
            a.cast(wdt)
        };
        a.matmul(weight).cast(DType::F32)
    };
    let w = routing.dense();
    // The zero blocks weighted zero (`[w0..h, 0, wh..2h, 0]` in halves).
    let (runs, held) = layout.closed();
    let w = match runs {
        0 => w,
        _ => {
            debug_assert_eq!(runs * held, e);
            let z = Tensor::<B, 2>::zeros([t, 1], (&x.device(), DType::F32));
            let runs = (0..runs).flat_map(|h| [w.clone().narrow(1, h * held, held), z.clone()]);
            Tensor::cat(runs.collect(), 1)
        }
    };
    let n = layout.blocks() / chunks.len();
    let mut out: Option<Tensor<B, 2>> = None;
    for (c, chunk) in chunks.iter().enumerate() {
        let a = act(
            product(x.clone(), &chunk.gate),
            product(x.clone(), &chunk.up),
        );
        let wc = w.clone().narrow(1, c * n, n);
        let scaled = a.reshape([t, n, ff]) * wc.reshape([t, n, 1]);
        let y = product(scaled.reshape([t, n * ff]), &chunk.down);
        out = Some(match out {
            None => y,
            Some(o) => o + y,
        });
    }
    out.expect("a chunk")
}

/// The fewest rows [`routed_experts`] takes grouped by expert ([`grouped_experts`]); below it, a
/// row's experts stream once a row. 32, a page's picks: at 32-row chunks the grouped form is 7.1%
/// faster end to end (runs `1797473792` / `1797480906`); [`set_grouped_rows`] for gates
/// that compare the two forms.
pub const GROUPED_ROWS: usize = 32;

fn grouped_rows() -> usize {
    GROUPED_ROWS_NOW.load(std::sync::atomic::Ordering::Relaxed)
}

static GROUPED_ROWS_NOW: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(GROUPED_ROWS);

/// Set the fewest rows [`routed_experts`] groups by expert (`usize::MAX`: never), process-wide,
/// for gates that compare the two forms.
#[doc(hidden)]
pub fn set_grouped_rows(rows: usize) {
    GROUPED_ROWS_NOW.store(rows, std::sync::atomic::Ordering::Relaxed);
}

/// `0`: the layout's zero block; `usize::MAX`: none.
static SKIP_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The block from which [`grouped_experts`]' pages read nothing (`docs/guide/mixture-of-experts.md`),
/// process-wide, for gates: `None`, the layout's zero block (the default); `usize::MAX`,
/// every page read (a halves layout only: with no zero block an unused page
/// names no block, so it is skipped whatever this says); any other block, a negative control
/// (**results wrong**: the pages of every expert from it on are taken as unused).
#[doc(hidden)]
pub fn probe_skip_from(block: Option<usize>) {
    SKIP_FROM.store(block.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// A prompt chunk's routed experts **grouped by expert**
/// (`docs/guide/mixture-of-experts.md`; ADR 0008's performance contract):
/// the card counts each expert's picks and lays them in pages of up to 32
/// (`burn_tt::route_pages`); each page gathers its tokens' rows of `x` and streams its expert's
/// `gate`, `up` and `down` once for them all (`burn_tt::matmul_grouped`), where the routed form
/// streams a token's 8 experts once a token. `down` writes each pick's own partial (its weight
/// applied before, as the routed form's); a token's partials are then added in its picks' order,
/// ascending expert id, from F32 zero, and on two cards each card's sum of its own experts' picks
/// is added over the cards, card 0's first (`burn_tt::sum_cards`). Not the routed form's bits: its
/// `down` is one chain over a token's 8 blocks. `None` where the card does not take it.
pub fn grouped_experts<B: Backend>(
    layout: ExpertLayout,
    experts: &DenseExperts<B>,
    x: Tensor<B, 2>,
    routing: &Routing<B>,
    act: &dyn Fn(Tensor<B, 2>, Tensor<B, 2>) -> Tensor<B, 2>,
) -> Option<Tensor<B, 2>> {
    grouped_experts_inner(layout, experts, x, routing, act, false)
}

fn grouped_experts_inner<B: Backend>(
    layout: ExpertLayout,
    experts: &DenseExperts<B>,
    x: Tensor<B, 2>,
    routing: &Routing<B>,
    act: &dyn Fn(Tensor<B, 2>, Tensor<B, 2>) -> Tensor<B, 2>,
    is_swiglu: bool,
) -> Option<Tensor<B, 2>> {
    use burn_tt::Routed;
    let [t, _] = x.dims();
    let (k, ff) = (routing.k(), layout.ff);
    if ff % 32 != 0 || x.dtype() != DType::F32 {
        return None;
    }
    let block = ff / 32;
    let (gate, up, down) = (experts.gate.val(), experts.up.val(), experts.down.val());
    let cards = burn_tt::tp::cards_of(&gate);
    let dev = x.device();
    let section = |name| burn_tt::profile::section::<B>(&dev, name);
    let s = section("dispatch");
    let pages = burn_tt::route_pages(&routing.ids, layout.experts, layout.zeros, cards)?;
    // Pages that hold no picks read nothing: they name the layout's zero block, or with none (one
    // card) a block past the weight's, which only a skipped page may name, so they are always
    // skipped there.
    let unused = match SKIP_FROM.load(std::sync::atomic::Ordering::Relaxed) {
        0 => pages.unused,
        usize::MAX if layout.zeros != burn_tt::Zeros::None => None,
        usize::MAX => pages.unused,
        block => Some(block),
    };
    let slots = pages.slots.clone();
    let p32 = pages.rows.dims()[0];
    let w = Tensor::cat(
        vec![
            routing.weights.clone().reshape([t * k, 1]),
            Tensor::<B, 2>::zeros([1, 1], (&x.device(), DType::F32)),
        ],
        0,
    );
    let wp = w.select(0, pages.picks.clone());
    drop(s);
    // Slice 1: fused L1-resident grouped MoE stage for one card's SwiGLU experts (skips
    // `x.select(0, pages.rows)` and keeps `a_page`, `g_page`, `u_page`, `h_page` wholly in L1).
    if is_swiglu && cards < 2 && !layout.halves() && dense_combine() {
        let s = section("experts_fused");
        if let Some(d) = burn_tt::moe_grouped_fused(
            &x,
            &pages.rows,
            &wp,
            &gate,
            &up,
            &down,
            &pages.ids,
            block,
            unused,
        ) {
            drop(s);
            let _s = section("combine");
            debug_assert_eq!(d.dims()[0], p32);
            DENSE_COMBINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(
                burn_tt::combine_dense(&d, &slots)
                    .expect("the combine of the dense rows of the fused grouped MoE"),
            );
        }
    }
    // Each page slot's token row of `x`.
    let xp = x.select(0, pages.rows.clone());
    let s = section("gate_up");
    let g = burn_tt::matmul_grouped(&xp, &gate, &pages.ids, block, Routed::Columns, unused)?;
    let u = burn_tt::matmul_grouped(&xp, &up, &pages.ids, block, Routed::Columns, unused)?;
    let h = act(g, u) * wp;
    drop(s);
    let s = section("down");
    // One card's experts, not the halves' oracle: `down` writes its rows laid dense and each pick
    // is read from there in one piece (`docs/guide/mixture-of-experts.md`), the same rows and the
    // same adds in the same order, so the same bits.
    if cards < 2 && !layout.halves() && dense_combine() {
        let d = burn_tt::matmul_grouped_dense(&h, &down, &pages.ids, block, Routed::Rows, unused)?;
        drop(s);
        let _s = section("combine");
        debug_assert_eq!(d.dims()[0], p32);
        DENSE_COMBINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Each token's picks' rows added in pick order from the first, as one op (stage 3): the
        // card took the dense product, so a combine it then refuses is an error, not another
        // form. On one card the cards' sum is the card's own (`burn_tt::sum_cards`).
        return Some(
            burn_tt::combine_dense(&d, &slots)
                .expect("the combine of the dense rows of the grouped `down`"),
        );
    }
    let d = burn_tt::matmul_grouped(&h, &down, &pages.ids, block, Routed::Rows, unused)?;
    drop(s);
    let _s = section("combine");
    debug_assert_eq!(d.dims()[0], p32);
    // A token's picks in order (ascending ids): each its partial's row, a pick not on this card
    // its zero row (the last slot, always unused).
    let sum = |slots: Tensor<B, 2, Int>| {
        let mut y: Option<Tensor<B, 2>> = None;
        for j in 0..k {
            let rows = slots.clone().narrow(1, j, 1).reshape([t]);
            let r = d.clone().select(0, rows);
            y = Some(match y {
                None => r,
                Some(s) => s + r,
            });
        }
        y
    };
    if layout.halves() && cards < 2 {
        // The two cards' oracle on one: each half's picks summed as its card sums them (the
        // other half's picks its zero row), then the halves, the first's first.
        let held = (layout.experts / 2) as i32;
        let past = routing.ids.clone().greater_equal_elem(held);
        let unused = (p32 - 1) as i32;
        let first = slots.clone().mask_fill(past.clone(), unused);
        let second = slots.mask_fill(past.bool_not(), unused);
        return Some(sum(first)? + sum(second)?);
    }
    burn_tt::sum_cards(&sum(slots)?)
}

/// Whether [`grouped_experts`] on one card's experts writes `down`'s rows dense and picks each
/// token's rows from them ([`probe_dense_combine`]): on by default.
fn dense_combine() -> bool {
    DENSE_COMBINE.load(std::sync::atomic::Ordering::Relaxed)
}

static DENSE_COMBINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

static DENSE_COMBINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many layers [`grouped_experts`] has combined from a `down` written as dense rows in this
/// process: for gates that show the form ran.
#[doc(hidden)]
pub fn probe_dense_combines() -> usize {
    DENSE_COMBINES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set whether [`grouped_experts`] combines from a `down` written as dense rows (on by default)
/// or from its tiles by face rows, as before: the same bits. Process-wide, for gates that compare
/// the two forms.
#[doc(hidden)]
pub fn probe_dense_combine(on: bool) {
    DENSE_COMBINE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `0`: on (the default); `1`: off; `2`: on ([`probe_moe_joined`]).
static JOINED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether [`routed_experts`] runs a visit's routed `gate` and `up` as one joined op
/// (`burn_tt::matmul_routed_pair`), bit for bit the two products alone: on
/// (`docs/learnings/performance-log.md`: Inkling 2 Mini -1.67% one card; two -1.79%). Off only through
/// [`probe_moe_joined`], for gates that compare the two forms.
pub fn moe_joined() -> bool {
    JOINED.load(std::sync::atomic::Ordering::Relaxed) != 1
}

/// Set [`moe_joined`] for this process (`None`: the default, on), for gates that compare the two
/// forms in one process. Process-wide.
#[doc(hidden)]
pub fn probe_moe_joined(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    JOINED.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The routed form of [`dense_experts`] on the card, or `None` where the card does not take it
/// (another backend, `ff` not whole tiles, `x` not F32): for each token its routed experts' blocks
/// (`routing`'s ids) of `experts`' whole matrices read by routed products
/// (`burn_tt::matmul_routed`): `gate` and `up` `[1, k ff]`, the activation, each expert's block
/// scaled by its weight, `down` over the `k` blocks in ascending expert order. The dense form's
/// operations on the chosen experts' columns, so the same bits: its unchosen columns are computed
/// apart and weighted zero, and their zero rows of `down` add exact zeros to the same ascending
/// chain. Several tokens (a prompt chunk, a batch) go through each routed product together, up to
/// `burn_tt::routed_rows_max` at once, each row's bits its own product's.
/// [`routed_experts`] for exact SwiGLU (`silu(g) * u`), allowing the fused L1-resident grouped
/// MoE expert-page stage when one card runs it.
pub fn routed_experts_swiglu<B: Backend>(
    layout: ExpertLayout,
    experts: &DenseExperts<B>,
    x: Tensor<B, 2>,
    routing: &Routing<B>,
) -> Option<Tensor<B, 2>> {
    routed_experts_inner(layout, experts, x, routing, &swiglu, true)
}

pub fn routed_experts<B: Backend>(
    layout: ExpertLayout,
    experts: &DenseExperts<B>,
    x: Tensor<B, 2>,
    routing: &Routing<B>,
    act: &dyn Fn(Tensor<B, 2>, Tensor<B, 2>) -> Tensor<B, 2>,
) -> Option<Tensor<B, 2>> {
    routed_experts_inner(layout, experts, x, routing, act, false)
}

fn routed_experts_inner<B: Backend>(
    layout: ExpertLayout,
    experts: &DenseExperts<B>,
    x: Tensor<B, 2>,
    routing: &Routing<B>,
    act: &dyn Fn(Tensor<B, 2>, Tensor<B, 2>) -> Tensor<B, 2>,
    is_swiglu: bool,
) -> Option<Tensor<B, 2>> {
    use burn_tt::Routed;
    let [t, _] = x.dims();
    let (k, ff) = (routing.k(), layout.ff);
    if ff % 32 != 0 || x.dtype() != DType::F32 {
        return None;
    }
    let block = ff / 32;
    if t >= grouped_rows() {
        if let Some(y) = grouped_experts_inner(layout, experts, x.clone(), routing, act, is_swiglu)
        {
            return Some(y);
        }
    }
    let (gate, up, down) = (experts.gate.val(), experts.up.val(), experts.down.val());
    let (ids, picked) = (&routing.ids, &routing.weights);
    // The halves' layout on one card: the two cards' oracle, each half's experts in turn (its
    // ids remapped on the card to its half's blocks, an id it does not hold to its zero block),
    // then the halves' sum, card 0's first. On two cards the experts are dealt by expert and the
    // engine runs each card's half of the one form below (`burn_tt::tp::place_experts`).
    let halves = match layout.halves() && burn_tt::tp::cards_of(&gate) < 2 {
        true => {
            let held = (layout.experts / 2) as i32;
            let h0 = ids
                .clone()
                .mask_fill(ids.clone().greater_equal_elem(held), held);
            let h1 = ids
                .clone()
                .sub_scalar(held)
                .mask_fill(ids.clone().lower_elem(held), held)
                .add_scalar(held + 1);
            vec![h0, h1]
        }
        false => vec![ids.clone()],
    };
    // A chunk's (or a batch's) rows through each routed product at once, as many as one takes
    // (`burn_tt::routed_rows_max`): row `i` of each is the one-row product of row `i`, bit for bit,
    // and the activation and weights act element by element, so the same bits as a row at a time
    // with one op a product (and on two cards one exchange of `down`'s halves) for the rows, not
    // one a row. One row (decode) is the same ops either way.
    let at_once = match t > 1 {
        true => burn_tt::routed_rows_max(&gate),
        false => 1,
    };
    let groups: Vec<(usize, usize)> = (0..t)
        .step_by(at_once)
        .map(|r| (r, at_once.min(t - r)))
        .collect();
    let rows = groups
        .iter()
        .map(|&(r, n)| {
            let xi = if n == t {
                x.clone()
            } else {
                x.clone().narrow(0, r, n)
            };
            let wi = picked.clone().narrow(0, r, n);
            let mut sum: Option<Tensor<B, 2>> = None;
            for ids in &halves {
                let (g, u) = match moe_joined() {
                    // One joined op: the same bits as the two products.
                    true => {
                        let [g, u] = burn_tt::matmul_routed_pair(
                            &xi,
                            &gate,
                            &up,
                            ids,
                            [r, k],
                            block,
                            Routed::Columns,
                        )?;
                        (g, u)
                    }
                    false => (
                        burn_tt::matmul_routed(&xi, &gate, ids, [r, k], block, Routed::Columns)?,
                        burn_tt::matmul_routed(&xi, &up, ids, [r, k], block, Routed::Columns)?,
                    ),
                };
                let scaled = act(g, u).reshape([n, k, ff]) * wi.clone().reshape([n, k, 1]);
                let y = burn_tt::matmul_routed(
                    &scaled.reshape([n, k * ff]),
                    &down,
                    ids,
                    [r, k],
                    block,
                    Routed::Rows,
                )?;
                sum = Some(match sum {
                    None => y,
                    Some(s) => s + y,
                });
            }
            sum
        })
        .collect::<Option<Vec<_>>>()?;
    Some(if rows.len() == 1 {
        rows.into_iter().next().expect("a row")
    } else {
        Tensor::cat(rows, 0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;
    use burn_flex::{Flex, FlexDevice};

    /// A source laid out gives what the matrix laid out holds, whole and by blocks that begin and end
    /// anywhere, zero blocks and experts alike.
    fn a_source_has_them_too() {
        use burn_tt::storage::Rows;
        for zeros in [Zeros::None, Zeros::Last, Zeros::Halves] {
            let layout = ExpertLayout {
                experts: 4,
                ff: 3,
                zeros,
            };
            for (dim, [rows, cols]) in [(0, [12, 5]), (1, [5, 12])] {
                let v: Vec<f32> = (1..=60).map(|i| i as f32).collect();
                let want = layout.lay_out(v.clone(), rows, cols, dim);
                let source = LaidOut {
                    layout,
                    inner: Rows::new(v, [rows, cols]),
                    dim,
                };
                let [r, c] = source.shape();
                assert_eq!(source.values(), want, "{zeros:?} along {dim}");
                for (r0, r1, c0, c1) in [(0, r, 2, 4), (1, 4, 0, c), (2, r, 1, c), (3, 5, 3, 5)] {
                    let stride = c1 - c0 + 2;
                    let mut out = vec![f32::NAN; (r1 - r0) * stride];
                    source.fill(r0..r1, c0..c1, &mut out, stride);
                    for (k, line) in out.chunks(stride).enumerate() {
                        assert_eq!(line[..c1 - c0], want[(r0 + k) * c + c0..][..c1 - c0]);
                        assert!(line[c1 - c0..].iter().all(|x| x.is_nan()), "past the block");
                    }
                }
            }
        }
    }

    /// The bank form against every expert computed and weighted (zero for the unrouted), in f64:
    /// three tokens, five experts, two a token.
    /// Each layout with zero blocks, against it built row by row: a zero block after each half, or
    /// after the last expert, along either dimension.
    #[test]
    fn a_layout_puts_its_zero_blocks_where_it_says() {
        a_source_has_them_too();
        let ff = 3;
        for (zeros, runs) in [(Zeros::None, 0), (Zeros::Last, 1), (Zeros::Halves, 2)] {
            let layout = ExpertLayout {
                experts: 4,
                ff,
                zeros,
            };
            assert_eq!(layout.blocks(), 4 + runs);
            let reference = |v: &[f32], cols: usize, dim: usize| -> Vec<f32> {
                if runs == 0 {
                    return v.to_vec();
                }
                let run = 4 / runs * ff;
                let mut out = Vec::new();
                // `down`'s rows are one long row of `cols`-wide pieces.
                let (line, piece) = if dim == 0 { (v.len(), cols) } else { (cols, 1) };
                for r in v.chunks(line) {
                    for held in r.chunks(run * piece) {
                        out.extend_from_slice(held);
                        out.resize(out.len() + ff * piece, 0.0);
                    }
                }
                out
            };
            for (rows, cols, dim) in [(5, 12, 1), (12, 7, 0)] {
                let v: Vec<f32> = (0..rows * cols).map(|i| i as f32 + 1.0).collect();
                assert_eq!(
                    layout.lay_out(v.clone(), rows, cols, dim),
                    reference(&v, cols, dim),
                    "{zeros:?}, dimension {dim}"
                );
            }
        }
    }

    /// The dense form over each layout computes the same bits: a zero block's rows add exact zeros.
    #[test]
    fn the_dense_form_is_the_same_over_every_layout() {
        let dev = FlexDevice;
        let (t, h, ff, e, k) = (3, 4, 6, 4, 2);
        let rand = |shape: [usize; 2]| {
            let t = Tensor::<Flex, 2>::random(shape, Distribution::Normal(0.0, 0.5), &dev);
            t.into_data().to_vec::<f32>().unwrap()
        };
        let x = Tensor::<Flex, 2>::random([t, h], Distribution::Normal(0.0, 1.0), &dev);
        let logits = Tensor::<Flex, 2>::random([t, e], Distribution::Normal(0.0, 1.0), &dev);
        let routing = softmax_routing(logits, k, true);
        let [gate, up, down] = [rand([h, e * ff]), rand([h, e * ff]), rand([e * ff, h])];
        let over = |zeros| {
            let layout = ExpertLayout {
                experts: e,
                ff,
                zeros,
            };
            let n = layout.blocks() * ff;
            let on = |v: &Vec<f32>, shape: [usize; 2], dim| {
                let [r, c] = if dim == 1 { [h, e * ff] } else { [e * ff, h] };
                let v = layout.lay_out(v.clone(), r, c, dim);
                Tensor::<Flex, 2>::from_data(burn::tensor::TensorData::new(v, shape), &dev)
            };
            let experts = DenseExperts::new(
                on(&gate, [h, n], 1),
                on(&up, [h, n], 1),
                on(&down, [n, h], 0),
            );
            dense_experts(layout, &[experts], x.clone(), &routing, &swiglu)
                .into_data()
                .to_vec::<f32>()
                .unwrap()
        };
        let want = over(Zeros::None);
        assert_eq!(over(Zeros::Last), want);
        assert_eq!(over(Zeros::Halves), want);
    }

    /// The bank form against every expert computed and weighted (zero for the unrouted), in f64:
    /// three tokens, five experts, two a token.
    #[test]
    fn the_bank_form_is_the_weighted_sum_of_the_routed_experts() {
        let dev = FlexDevice;
        let (t, h, ff, e, k) = (3, 4, 6, 5, 2);
        let x = Tensor::<Flex, 2>::random([t, h], Distribution::Normal(0.0, 1.0), &dev);
        let logits = Tensor::<Flex, 2>::random([t, e], Distribution::Normal(0.0, 1.0), &dev);
        let routing = softmax_routing(logits.clone(), k, true);
        let rand = |n| {
            Tensor::<Flex, 1>::random([n], Distribution::Normal(0.0, 0.5), &dev)
                .into_data()
                .to_vec::<f32>()
                .unwrap()
        };
        let bank: Vec<Arc<ExpertWeights>> = (0..e)
            .map(|_| {
                Arc::new(ExpertWeights {
                    gate: rand(h * ff),
                    up: rand(h * ff),
                    down: rand(ff * h),
                })
            })
            .collect();
        let out = bank_experts(x.clone(), &routing, ff, &|j| bank[j].clone(), &swiglu)
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        let xv: Vec<f64> = x
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let lv: Vec<f64> = logits
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        for i in 0..t {
            let row = &lv[i * e..][..e];
            let max = row.iter().cloned().fold(f64::MIN, f64::max);
            let p: Vec<f64> = row.iter().map(|v| (v - max).exp()).collect();
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            let chosen = &order[..k];
            let total: f64 = chosen.iter().map(|&j| p[j]).sum();
            for o in 0..h {
                let mut want = 0.0;
                for &j in chosen {
                    let w = p[j] / total;
                    let ex = &bank[j];
                    for f in 0..ff {
                        let g: f64 = (0..h)
                            .map(|c| xv[i * h + c] * ex.gate[c * ff + f] as f64)
                            .sum();
                        let u: f64 = (0..h)
                            .map(|c| xv[i * h + c] * ex.up[c * ff + f] as f64)
                            .sum();
                        let a = g / (1.0 + (-g).exp()) * u;
                        want += w * a * ex.down[f * h + o] as f64;
                    }
                }
                let got = out[i * h + o] as f64;
                assert!(
                    (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "{i} {o}: {got} vs {want}"
                );
            }
        }
    }
}
