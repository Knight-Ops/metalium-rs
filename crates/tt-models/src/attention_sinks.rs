//! Attention with an additive bias and sink logits, for any model: a per-row, per-position bias
//! on the scores (a relative-position bias, ALiBi) and a sink logit a query row, a softmax term with
//! no value (attention sinks). On the card a decode step's rows run as one op
//! (`burn_tt::attention_sinks`); elsewhere, and where the op does not take the shapes, the same
//! composition in Burn's ops.

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Tensor};

/// `softmax([scale q K^T + bias, masked; sink]) V`, the sink's column dropped: `q` `[b, h, t, d]`,
/// `k`/`v` `[b, kv, l, d]`/`[b, kv, l, dv]` (`h` a multiple of `kv`: query head `i` reads key/value
/// head `i / (h / kv)`), `mask` `[1, 1, t, l]` (`true` not attended), `bias` `[b, h, t, l]`,
/// `sink` `[b, h, t, 1]`. The result is `[b, h, t, dv]`, F32. In this order, unclamped:
///
/// ```text
/// s = q K^T * scale + bias, masked to -inf;  top = max_pair(max_dim(s), sink)
/// e = exp(s - top);  (e / (sum(e) + exp(sink - top))) V
/// ```
///
/// A decode step's rows (`t` 1) on the card are one op, bit for bit this composition: each key/value
/// head's query rows folded into one job (`burn_tt::attention_sinks`), keys and values read as they
/// lie (a BF16 cache's widened values, bit for bit).
#[allow(clippy::too_many_arguments)]
pub fn attention_sinks<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    bias: Tensor<B, 4>,
    sink: Tensor<B, 4>,
    scale: f64,
) -> Tensor<B, 4> {
    let [b, h, t, d] = q.dims();
    let [_, kv, l, _] = k.dims();
    let dv = v.dims()[3];
    let groups = h / kv;
    if t == 1 && mask.dims() == [1, 1, 1, l] {
        let fold = |x: Tensor<B, 4>, c: usize| x.reshape([b, kv, groups, c]);
        if let Some(out) = burn_tt::attention_sinks(
            &fold(q.clone(), d),
            &k,
            &v,
            &mask,
            &fold(bias.clone(), l),
            &fold(sink.clone(), 1),
            scale,
        ) {
            return out.reshape([b, h, t, dv]);
        }
    }
    let repeat = |x: Tensor<B, 4>| crate::llama::repeat_kv(x.cast(DType::F32), groups);
    let (k, v) = (repeat(k), repeat(v));
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + bias;
    let scores = scores.mask_fill(mask.expand([b, h, t, l]), f32::NEG_INFINITY);
    let top = scores.clone().max_dim(3).max_pair(sink.clone());
    let e = (scores - top.clone().expand([b, h, t, l])).exp();
    let denom = e.clone().sum_dim(3) + (sink - top).exp();
    (e / denom.expand([b, h, t, l])).matmul(v)
}
