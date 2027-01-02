//! Attention's backward pass as one op and two products.

use super::dot_product_attention::causal_block;
use super::*;
use crate::server::{AttentionGradient, AttentionOperands};
use tt_kernels::attention::{gradient_fits, GradientHead};

/// What no query attends.
pub(crate) enum Hidden<'a> {
    /// The keys past a query's own position, counted from the last ones.
    Later,
    /// `[1, 1, t, l]`: where it is `true`.
    Where(&'a TtTensor),
}

/// Attention's backward pass but for its last two products (`Session::attention_gradient`), for the gradient `grad`
/// (`[b, h, t, dv]`) of the attention of `query` (`[b, h, t, d]`) over `key` and `value` (`[b, h, l, _]`), all F32:
/// the probabilities and the scores' gradient, `[b, h, t, l]`, and the queries' gradient. `None` where it does not
/// apply: a head that is not whole tiles or does not fit L1, a mask of another shape, a routed or exact product.
pub(crate) fn attention_gradient(
    [query, key, value, grad]: [&TtTensor; 4],
    hidden: Hidden<'_>,
    scale: f64,
) -> Option<[TtTensor; 3]> {
    let device = query.device;
    let operands = [query, key, value, grad];
    if !crate::switches::attention_gradient()
        || !has_attention_kernels(device)
        || operands
            .iter()
            .any(|x| x.device != device || !x.is_stored_f32() || x.shape().num_dims() != 4)
    {
        return None;
    }
    let [qs, ks, vs, gs] = operands.map(|x| x.shape().to_vec());
    let (batch, t, d, l, dv) = ([qs[0], qs[1]], qs[2], qs[3], ks[2], vs[3]);
    let dims = [t, d, l, dv];
    let of = |s: &[usize], own: [usize; 2]| s[..2] == batch && s[2..] == own;
    if !of(&ks, [l, d]) || !of(&vs, [l, dv]) || !of(&gs, [t, dv]) || !gradient_fits(dims) {
        return None;
    }
    let (mask, causal) = match hidden {
        Hidden::Later => (causal_block(device, [t, l]), true),
        Hidden::Where(mask) if mask.shape().to_vec() == [1, 1, t, l] => (mask.clone(), false),
        Hidden::Where(_) => return None,
    };
    let mask = plain_dram(&mask);
    if [mask.buffer.rows, mask.buffer.cols] != [t, l] {
        return None;
    }
    let blocks = operands.map(|x| {
        let (id, blocks) = float::operand_blocks(x, &batch)?;
        let whole = |b: &crate::Block| !b.transposed && b.at.iter().all(|at| at % 32 == 0);
        blocks.iter().all(whole).then_some((id, blocks))
    });
    let [Some((q, q_at)), Some((k, k_at)), Some((v, v_at)), Some((g, g_at))] = blocks else {
        return None;
    };
    let heads = (0..batch[0] * batch[1])
        .map(|i| GradientHead {
            q: q_at[i].at,
            k: k_at[i].at,
            v: v_at[i].at,
            grad: g_at[i].at,
        })
        .collect();
    let mask = mask.buffer.id;
    let asked = AttentionGradient {
        heads,
        dims,
        causal,
        scale: scale as f32,
    };
    let made =
        crate::server::attention_gradient(device, AttentionOperands { q, k, v, mask }, g, asked);
    let widths = [l, l, d];
    Some(std::array::from_fn(|i| {
        let strides = vec![[batch[1] * t, 0], [t, 0], [1, 0], [0, 1]];
        let shape = [batch[0], batch[1], t, widths[i]];
        result_view(result_dram(device, made[i]), [0, 0], strides, shape)
    }))
}
