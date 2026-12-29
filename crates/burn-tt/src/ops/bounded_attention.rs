//! Attention over many positions for a head whose scores are bounded, one kernel a block of keys.

use burn_tensor::Tensor;

use super::card_op::{
    burn_float, callers_numerics, card_op_or, device_float, float, tt_device, under,
};
use super::*;

/// Keys and values an [`attention_bounded`] reads: a cache's, or a chunk's own.
#[derive(Clone, Debug)]
pub struct BoundedKeys<B: burn_backend::Backend> {
    /// `[b, kv, l, d]` and `[b, kv, l, dv]`, F32 or BF16.
    pub k: Tensor<B, 4>,
    pub v: Tensor<B, 4>,
    /// Added to the scores before the scale, of the keys' dtype: zero for a key seen and
    /// [`BOUNDED_MASKED`] for one that is not. `None`: every key is seen.
    pub bias: Option<BoundedBias<B>>,
}

/// The bias of an [`attention_bounded`]'s keys, a row a key.
#[derive(Clone, Debug)]
pub enum BoundedBias<B: burn_backend::Backend> {
    /// `[l, 1]`: every query alike.
    Shared(Tensor<B, 2>),
    /// `[l, t]`: column `r` each head's row `r`.
    Position(Tensor<B, 2>),
    /// `[l, b]`: column `s` every query of sequence `s`.
    Sequence(Tensor<B, 2>),
    /// `[l, 32 b]`: column `32 s + r` row `r` of every tile of sequence `s`'s queries.
    Tile(Tensor<B, 2>),
}

impl<B: burn_backend::Backend> BoundedBias<B> {
    fn tensor(&self) -> &Tensor<B, 2> {
        match self {
            Self::Shared(x) | Self::Position(x) | Self::Sequence(x) | Self::Tile(x) => x,
        }
    }
}

/// Which [`BoundedBias`] a tensor is.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BiasKind {
    Shared,
    Position,
    Sequence,
    Tile,
}

impl BiasKind {
    fn of<B: burn_backend::Backend>(bias: &BoundedBias<B>) -> Self {
        match bias {
            BoundedBias::Shared(_) => Self::Shared,
            BoundedBias::Position(_) => Self::Position,
            BoundedBias::Sequence(_) => Self::Sequence,
            BoundedBias::Tile(_) => Self::Tile,
        }
    }

    fn over<B: burn_backend::Backend>(self, x: Tensor<B, 2>) -> BoundedBias<B> {
        match self {
            Self::Shared => BoundedBias::Shared(x),
            Self::Position => BoundedBias::Position(x),
            Self::Sequence => BoundedBias::Sequence(x),
            Self::Tile => BoundedBias::Tile(x),
        }
    }

    /// Its columns for `b` sequences of `t` positions.
    pub(super) fn cols(self, [b, t]: [usize; 2]) -> usize {
        match self {
            Self::Shared => 1,
            Self::Position => t,
            Self::Sequence => b,
            Self::Tile => 32 * b,
        }
    }
}

/// The bias of a key a query does not see.
pub const BOUNDED_MASKED: f32 = tt_kernels::attention_bounded::MASKED;

/// Attention over many positions for a head whose scores are bounded, one kernel a block of keys
/// (`tt_kernels::attention_bounded`): `q` `[b, h, t, d]`, `t` whole tile rows, each key/value
/// head's `h / kv` query heads together, against the keys of every segment: `softmax((q k^T + bias)
/// scale) v`, `[b, h, t, dv]`. On the card the queries are read where they lie if each head's are
/// whole tiles of a buffer (a projection's columns), and the result lies as a projection reads it,
/// a position's heads along one row.
///
/// **The caller answers for the bound**: `|q k^T scale| <=` [`tt_kernels::attention_bounded::MAX_SCORE`]
/// for every query and key (normed ones, say), and every query sees a key. The performance
/// contract's. `None` on another backend, under the reference contract, or where the card's op
/// does not take the shapes (named, `attention_fallbacks_named`): the caller composes. In `Tt`'s
/// fusion stream one custom op.
pub fn attention_bounded<B: burn_backend::Backend>(
    q: &Tensor<B, 4>,
    segments: &[BoundedKeys<B>],
    scale: f64,
) -> Option<Tensor<B, 4>> {
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) || segments.is_empty() {
        return None;
    }
    let numerics = callers_numerics::<B>(&q.device());
    if numerics.is_some_and(|numerics| numerics != crate::Numerics::Performance) {
        return None;
    }
    let ([b, h, t, _], [_, _, _, dv]) = (q.dims(), segments[0].v.dims());
    let mut inputs = vec![float(q.clone())?];
    for s in segments {
        inputs.extend([float(s.k.clone())?, float(s.v.clone())?]);
        if let Some(bias) = &s.bias {
            inputs.push(float(bias.tensor().clone())?);
        }
    }
    let kinds: std::sync::Arc<[Option<BiasKind>]> = segments
        .iter()
        .map(|s| s.bias.as_ref().map(BiasKind::of))
        .collect();
    let also = kinds.clone();
    let made = card_op_or(
        "burn-tt:attention_bounded",
        inputs,
        [(&[b, h, t, dv], DType::F32)],
        move |x| under(numerics, || bounded_native(x, &kinds, scale)),
        move |x| {
            under(numerics, || {
                let _charged = crate::report::charge(ATTENTION_COMPOSED);
                let mut x = x.into_iter();
                let q = burn_float(x.next().expect("the queries"));
                let segments: Vec<_> = keys(x, &also)
                    .map(|(k, v, bias)| BoundedKeys {
                        k: burn_float(k),
                        v: burn_float(v),
                        bias: bias.map(|(x, kind)| kind.over(burn_float(x))),
                    })
                    .collect();
                [device_float(attention_bounded_folded(q, &segments, scale))]
            })
        },
    );
    made.map(|[y]| y.float())
}

/// The segments of an [`attention_bounded`]'s operands after its queries, `kinds` their biases'.
fn keys<'a>(
    mut x: impl Iterator<Item = TtTensor> + 'a,
    kinds: &'a [Option<BiasKind>],
) -> impl Iterator<Item = module::BoundedTensors> + 'a {
    let mut next = move || x.next().expect("an operand for each the segments declare");
    kinds
        .iter()
        .map(move |kind| (next(), next(), kind.map(|kind| (next(), kind))))
}

/// [`attention_bounded`] as the card's op: `x` the queries, then each segment's keys, values and
/// bias. `None` where it does not take them.
fn bounded_native(x: &[TtTensor], kinds: &[Option<BiasKind>], scale: f64) -> Option<[TtTensor; 1]> {
    let (q, rest) = x.split_first()?;
    let on = ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed);
    if !on || !crate::server::supports_dram(q.device) {
        return None;
    }
    let segments: Vec<module::BoundedTensors> = keys(rest.iter().cloned(), kinds).collect();
    let _op = crate::report::enter("attention/bounded", true);
    let y = module::attention_bounded_rows(q, &segments, scale)?;
    crate::report::made(true);
    Some([y])
}

/// Whether [`attention_bounded`] is an op of `device`'s: a `burn-tt` device with GDDR execution
/// under the performance contract (a trace's capture included). What a caller asks before it makes
/// the biases.
pub fn attention_bounded_on<B: burn_backend::Backend>(device: &B::Device) -> bool {
    ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
        && tt_device::<B>(device)
            .is_some_and(|d| crate::server::supports_dram(d) && crate::numerics::reorders(d))
}

/// [`attention_bounded`]'s composition, whose rounding is not the op's: the segments' keys end to
/// end, a softmax over the biased scores, the product with the values (all widened to F32).
pub fn attention_bounded_folded<B: burn_backend::Backend>(
    q: Tensor<B, 4>,
    segments: &[BoundedKeys<B>],
    scale: f64,
) -> Tensor<B, 4> {
    let [b, h, t, d] = q.dims();
    let kv = segments[0].k.dims()[1];
    let m = h / kv * t;
    let q = q.reshape([b, kv, m, d]);
    let scores = segments.iter().map(|s| {
        let l = s.k.dims()[2];
        let y = q
            .clone()
            .matmul(s.k.clone().cast(DType::F32).swap_dims(2, 3));
        match &s.bias {
            None => y,
            Some(bias) => {
                let columns = bias.tensor().clone().cast(DType::F32).swap_dims(0, 1);
                let bias = match bias {
                    BoundedBias::Shared(_) => columns.reshape([1, 1, 1, l]),
                    BoundedBias::Position(_) => columns.reshape([1, 1, t, l]),
                    BoundedBias::Sequence(_) => columns.reshape([b, 1, 1, l]),
                    BoundedBias::Tile(_) => {
                        columns.reshape([b, 1, 32, l]).repeat_dim(2, t.div_ceil(32))
                    }
                };
                let y = y.reshape([b, h, t, l]) + bias;
                y.reshape([b, kv, m, l])
            }
        }
    });
    let s = Tensor::cat(scores.collect(), 3).mul_scalar(scale);
    let v = segments.iter().map(|s| s.v.clone().cast(DType::F32));
    let v = Tensor::cat(v.collect(), 2);
    burn_tensor::activation::softmax(s, 3)
        .matmul(v)
        .reshape([b as i32, h as i32, t as i32, -1])
}
