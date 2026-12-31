//! Attention with an additive bias and sink logits, whole or in parts over blocks of keys,
//! each as one op beside its composition.

use burn_tensor::{Bool, Int, Tensor};

use super::card_op::{
    boolean, burn_bool, burn_float, burn_int, callers_numerics, card_op_or, device_float, float,
    int, under,
};
use super::*;
use crate::server::AttentionOperands;

/// Attention with an additive bias and sink logits, a decode step's rows, as one op on the card
/// (`module::attention_sinks_rows`, `tt_kernels::attention::Softmax::BiasSink`), bit for bit the
/// composition a model writes in Burn:
///
/// ```text
/// s = q.matmul(k^T).mul_scalar(scale) + bias;  s = s.mask_fill(mask, -inf)
/// top = s.max_dim(3).max_pair(sink);  e = (s - top).exp()
/// (e / (e.sum_dim(3) + (sink - top).exp())).matmul(v)
/// ```
///
/// `q` `[b, h, m, d]` (a key/value head's query rows folded into `m`), `k`/`v` `[b, h, l, d]` /
/// `[b, h, l, dv]` (F32, or BF16 read as they lie), `mask` `[1, 1, 1, l]` (one row for every query
/// row), `bias` `[b, h, m, l]`, `sink` `[b, h, m, 1]`. `None` on another backend, with attention as
/// one op turned off, or where the op does not take the shapes or layouts: the caller composes.
pub fn attention_sinks<B: burn_backend::Backend>(
    q: &Tensor<B, 4>,
    k: &Tensor<B, 4>,
    v: &Tensor<B, 4>,
    mask: &Tensor<B, 4, Bool>,
    bias: &Tensor<B, 4>,
    sink: &Tensor<B, 4>,
    scale: f64,
) -> Option<Tensor<B, 4>> {
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let ([b, h, m, _], [_, _, _, dv]) = (q.dims(), v.dims());
    let made = card_op_or(
        "burn-tt:attention_sinks",
        [
            float(q.clone())?,
            float(k.clone())?,
            float(v.clone())?,
            boolean(mask.clone()),
            float(bias.clone())?,
            float(sink.clone())?,
        ],
        [(&[b, h, m, dv], DType::F32)],
        move |[q, k, v, mask, bias, sink]| {
            if !runs_on(q) {
                return None;
            }
            let _op = crate::report::enter("attention/sinks", true);
            let y = module::attention_sinks_rows(
                AttentionOperands { q, k, v, mask },
                bias,
                sink,
                scale,
            )?;
            crate::report::made(true);
            Some([y])
        },
        move |[q, k, v, mask, bias, sink]| {
            let [q, k, v, bias, sink] = [q, k, v, bias, sink].map(burn_float);
            let mask = burn_bool(mask);
            [device_float(attention_sinks_folded(
                q, k, v, mask, bias, sink, scale,
            ))]
        },
    );
    made.map(|[y]| y.float())
}

/// Whether attention as one op is on, and runs on `x`'s device.
fn runs_on(x: &TtTensor) -> bool {
    ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
        && crate::server::supports_dram(x.device)
}

/// [`attention_sinks`]' composition over its folded rows (`q` `[b, h, m, d]` against `k`/`v`
/// `[b, h, l, _]`, each key/value head's query rows its own): the same ops a model writes over
/// its query heads, each row's arithmetic the same (a product's output row is its query row's
/// alone; the reductions are a row's), the keys and values widened to F32.
pub fn attention_sinks_folded<B: burn_backend::Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    bias: Tensor<B, 4>,
    sink: Tensor<B, 4>,
    scale: f64,
) -> Tensor<B, 4> {
    let [b, h, m, _] = q.dims();
    let l = k.dims()[2];
    let (k, v) = (k.cast(DType::F32), v.cast(DType::F32));
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + bias;
    let scores = scores.mask_fill(mask.expand([b, h, m, l]), f32::NEG_INFINITY);
    let top = scores.clone().max_dim(3).max_pair(sink.clone());
    let e = (scores - top.clone().expand([b, h, m, l])).exp();
    let denom = e.clone().sum_dim(3) + (sink - top).exp();
    (e / denom.expand([b, h, m, l])).matmul(v)
}

/// The most blocks [`attention_partials`]' one op reads where the card chooses them (`blocks`: an
/// index's registers, `0..32`): more are composed ([`ATTENTION_COMPOSED`]), and said so
/// ([`fallback_named`]). Every block in order (no `blocks`) has no such limit.
pub const ATTENTION_MAX_BLOCKS: usize = 32;

/// The report's, a capture's and the profile's name for the jobs of [`attention_partials`]'
/// composition run in its place on `Tt` (`docs/guide/attention.md`): every op of the
/// composed path is charged to it, not to its own Burn op.
pub const ATTENTION_COMPOSED: &str = "attention/partials composed";

/// How many distinct refusals [`fallback_named`] has reported.
static FALLBACKS_NAMED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Say once (on standard error, `burn-tt:`) why [`attention_partials`]' one op refused a shape it
/// otherwise takes: a limit of the op, not a choice, so the composed path that runs instead is
/// slower without anything else saying so. Each distinct reason and shape is said once.
pub(super) fn fallback_named(why: String) {
    let mut named = FALLBACKS_NAMED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !named.contains(&why) {
        eprintln!(
            "burn-tt: attention as one op refused: {why}; composing it ({ATTENTION_COMPOSED})"
        );
        named.push(why);
    }
}

/// Every refusal [`fallback_named`] has reported, in order. Dev-facing, for gates.
#[doc(hidden)]
pub fn attention_fallbacks_named() -> Vec<String> {
    FALLBACKS_NAMED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// What the block part of a flash-style attention is asked for ([`attention_partials`]): each query
/// row against each block of keys.
#[derive(Clone, Debug)]
pub struct PartialAttention<B: burn_backend::Backend> {
    /// `[b, kv, m, d]`: a key/value head's `m = groups t` query rows folded.
    pub q: Tensor<B, 4>,
    /// `[b, kv, l, d]` and `[b, kv, l, dv]`: F32, or BF16 read as they lie.
    pub k: Tensor<B, 4>,
    pub v: Tensor<B, 4>,
    /// `[1, 1, 1, l]` (one row for every row), `[1, 1, t, l]` (each head's row `r` its row `r`, a
    /// chunk's causal ends) or `[1, 1, m, l]` (every folded row its own, the same for every
    /// key/value head).
    pub mask: Tensor<B, 4, Bool>,
    /// `[b, kv, m, l]`.
    pub bias: Tensor<B, 4>,
    /// The blocks the card chooses (`[1, nb]`, I32): block `j` is `k`'s and `v`'s block
    /// `blocks[j]` (`0..l / lb`), and `mask` and `bias` are `nb lb` columns wide, block `j`'s at
    /// `j lb` (a sliding layer's window). Without them every block, `nb = l / lb`.
    pub blocks: Option<Tensor<B, 2, Int>>,
    pub scale: f64,
    /// Keys a block.
    pub lb: usize,
    /// Query rows a query head.
    pub t: usize,
}

/// A flash-style attention's block part (`tt_models::attention_sinks::attention_sinks_flash`) as
/// one op on the card (`module::attention_partials_rows`), bit for bit its composition
/// ([`attention_partials_folded`]). The result `[o_b, m_b, l_b]`, each `[b kv groups, nb, t, _]`.
/// `None` on another backend or with attention as one op turned off: the caller composes. In `Tt`'s
/// fusion stream one custom op, its composition where the card's op does not take the layouts it
/// finds.
pub fn attention_partials<B: burn_backend::Backend>(
    x: &PartialAttention<B>,
) -> Option<[Tensor<B, 4>; 3]> {
    let PartialAttention {
        q,
        k,
        v,
        mask,
        bias,
        blocks,
        ..
    } = x;
    let (scale, lb, t) = (x.scale, x.lb, x.t);
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    if t == 0 || m % t != 0 || lb == 0 || l % lb != 0 {
        return None;
    }
    let nb = blocks.as_ref().map_or(l / lb, |x| x.dims()[1]);
    if blocks.as_ref().is_some_and(|x| x.dims()[0] != 1 || nb == 0) {
        return None;
    }
    let rows = b * kv * (m / t);
    let mut inputs = vec![
        float(q.clone())?,
        float(k.clone())?,
        float(v.clone())?,
        boolean(mask.clone()),
        float(bias.clone())?,
    ];
    inputs.extend(blocks.as_ref().map(|x| int(x.clone())));
    let made = card_op_or(
        "burn-tt:attention_partials",
        inputs,
        [
            (&[rows, nb, t, dv], DType::F32),
            (&[rows, nb, t, 1], DType::F32),
            (&[rows, nb, t, 1], DType::F32),
        ],
        move |x| {
            let [q, k, v, mask, bias, blocks @ ..] = &x[..] else {
                unreachable!("five operands, and the blocks if they are chosen")
            };
            if !runs_on(q) {
                return None;
            }
            let _op = crate::report::enter("attention/partials", true);
            let blocks = blocks.first();
            let ys = module::attention_partials_rows(
                AttentionOperands { q, k, v, mask },
                bias,
                blocks,
                scale,
                lb,
                t,
            )?;
            crate::report::made(true);
            Some(ys)
        },
        move |x| {
            let _charged = crate::report::charge(ATTENTION_COMPOSED);
            let mut x = x.into_iter();
            let mut next = || x.next().expect("five operands");
            let [q, k, v] = std::array::from_fn(|_| burn_float(next()));
            let (mask, bias) = (burn_bool(next()), burn_float(next()));
            let blocks = x.next().map(burn_int);
            let x = PartialAttention {
                q,
                k,
                v,
                mask,
                bias,
                blocks,
                scale,
                lb,
                t,
            };
            attention_partials_folded(x).map(device_float)
        },
    );
    made.map(|ys| ys.map(super::card_op::Operand::float))
}

/// A flash-style attention's whole rows as one op on the card (`module::attention_online_rows`,
/// `tt_kernels::attention::attention_online`): `q` `[b, kv, m, d]` (a key/value head's
/// `m = groups t` query rows folded, `t` whole tile rows), `k`/`v` `[b, kv, l, d]`/`[b, kv, l, dv]`
/// (F32, or BF16 read as they lie), `mask` `[1, 1, 1, l]` (one row for every row) or `[1, 1, t, l]`
/// (each head's row `r` its row `r`, a chunk's causal ends), blocks of `lb` keys:
/// `softmax(q k^T scale, masked) v`, `[b, kv, m, dv]`, its blocks combined as they come (a running
/// maximum and sum, `tt_kernels::attention::Softmax::Online`). The performance contract's: not
/// bit for bit [`attention_online_folded`], within the bound its gate derives. `None` on another
/// backend, with attention as one op turned off, or where the card's op does not take the shapes:
/// the caller composes. In `Tt`'s fusion stream one custom op, its composition where the card's op
/// does not take the layouts it finds.
pub fn attention_online<B: burn_backend::Backend>(
    q: &Tensor<B, 4>,
    k: &Tensor<B, 4>,
    v: &Tensor<B, 4>,
    mask: &Tensor<B, 4, Bool>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<Tensor<B, 4>> {
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let rows = mask.dims()[2];
    if t == 0 || t % 32 != 0 || m % t != 0 || lb == 0 || l % lb != 0 || ![1, t].contains(&rows) {
        fallback_named(format!(
            "online attention: {t} rows a head, blocks of {lb}, a mask of {rows} rows, queries {:?}, keys {:?}",
            q.dims(),
            k.dims()
        ));
        return None;
    }
    let numerics = callers_numerics::<B>(&q.device());
    let made = card_op_or(
        "burn-tt:attention_online",
        [
            float(q.clone())?,
            float(k.clone())?,
            float(v.clone())?,
            boolean(mask.clone()),
        ],
        [(&[b, kv, m, dv], DType::F32)],
        move |[q, k, v, mask]| {
            if !runs_on(q) {
                return None;
            }
            under(numerics, || {
                let _op = crate::report::enter("attention/online", true);
                let y = module::attention_online_rows(
                    AttentionOperands { q, k, v, mask },
                    scale,
                    lb,
                    t,
                )?;
                crate::report::made(true);
                Some([y])
            })
        },
        move |[q, k, v, mask]| {
            under(numerics, || {
                let _charged = crate::report::charge(ATTENTION_COMPOSED);
                let ([q, k, v], mask) = ([q, k, v].map(burn_float), burn_bool(mask));
                [device_float(attention_online_folded(
                    q, k, v, mask, scale, t,
                ))]
            })
        },
    );
    made.map(|[y]| y.float())
}

/// [`attention_online`]'s composition: each query head's `t` rows against the mask's (one row, or
/// row `r` its row `r`), the row's maximum clamped below at `-f32::MAX`, `exp(s - m)`, its sum
/// clamped below at `f32::MIN_POSITIVE`, the product with the values over the sum (the keys and
/// values widened to F32). Its rounding is not the op's: the op sums its blocks as they come.
pub fn attention_online_folded<B: burn_backend::Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    scale: f64,
    t: usize,
) -> Tensor<B, 4> {
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let groups = m / t;
    let s = q
        .matmul(k.cast(DType::F32).swap_dims(2, 3))
        .mul_scalar(scale)
        .reshape([b, kv * groups, t, l]);
    let s = s
        .mask_fill(mask.expand([b, kv * groups, t, l]), f32::NEG_INFINITY)
        .reshape([b, kv, m, l]);
    let mx = s.clone().max_dim(3).clamp_min(-f32::MAX);
    let p = (s - mx.expand([b, kv, m, l])).exp();
    let sum = p.clone().sum_dim(3).clamp_min(f32::MIN_POSITIVE);
    p.matmul(v.cast(DType::F32)) / sum.expand([b, kv, m, dv])
}

/// [`attention_partials`]' composition over its folded rows, the block part of
/// `tt_models::attention_sinks::attention_sinks_flash` row for row: each row's scores over each
/// block, its maximum clamped below at `-f32::MAX`, `exp(s - m_b)`, their sum and their product
/// with the block's values (the keys and values widened to F32). With `blocks`, the keys and
/// values are first those blocks' rows, in order.
pub fn attention_partials_folded<B: burn_backend::Backend>(
    x: PartialAttention<B>,
) -> [Tensor<B, 4>; 3] {
    let PartialAttention {
        q,
        k,
        v,
        mask,
        bias,
        blocks,
        scale,
        lb,
        t,
    } = x;
    let (k, v) = match blocks {
        Some(ix) => {
            let nb = ix.dims()[1];
            let device = ix.device();
            let at = ix.reshape([nb, 1]).mul_scalar(lb as i64).expand([nb, lb])
                + Tensor::<B, 1, Int>::arange(0..lb as i64, &device)
                    .reshape([1, lb])
                    .expand([nb, lb]);
            let at = at.reshape([nb * lb]);
            (k.select(2, at.clone()), v.select(2, at))
        }
        None => (k, v),
    };
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let (nb, n, groups) = (l / lb, b * kv, m / t);
    // The scores masked as they lie (each query head's `t` rows against the mask's), then in
    // blocks, `[b kv, nb, groups t, lb]`.
    let s = q
        .matmul(k.cast(DType::F32).swap_dims(2, 3))
        .mul_scalar(scale)
        + bias;
    let s = if mask.dims()[2] == m && m > t {
        // Every folded row its own mask row.
        s.mask_fill(mask.expand([b, kv, m, l]), f32::NEG_INFINITY)
    } else {
        s.reshape([b, kv * groups, t, l])
            .mask_fill(mask.expand([b, kv * groups, t, l]), f32::NEG_INFINITY)
    };
    let s = s.reshape([n, m, nb, lb]).swap_dims(1, 2);
    let vb = v.cast(DType::F32).reshape([n, nb, lb, dv]);
    let mm = s.clone().max_dim(3).clamp_min(-f32::MAX);
    let p = (s - mm.clone().expand([n, nb, m, lb])).exp();
    let ll = p.clone().sum_dim(3);
    let o = p.matmul(vb);
    // `[b kv, nb, groups t, _]` -> `[b kv groups, nb, t, _]`.
    let unfold = |x: Tensor<B, 4>, c: usize| {
        x.reshape([n, nb, groups, t * c])
            .swap_dims(1, 2)
            .reshape([n * groups, nb, t, c])
    };
    [unfold(o, dv), unfold(mm, 1), unfold(ll, 1)]
}
