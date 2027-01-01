//! Top-k picks of a row, and a long row folded for them.

use super::card_op::{card_op, float, int};
use super::*;

/// The indices of each row's `k` largest elements of `x` (`[rows, n]`, F32), **ascending**, as
/// `[rows, k]` I32, chosen on the card as one op (`Session::top_k_ids`): argmax's order (any NaN
/// above every number, `-0` and `+0` equal, of equal values the first), so they are a stable
/// descending sort's first `k`, sorted. A mixture-of-experts router's choice, which the routed
/// products read where it is (`docs/guide/mixture-of-experts.md`), and sampling's top-k over a vocabulary
/// (partials over units, then levels, then a choice). `None` on another backend or for `k` past
/// `tt_kernels::sfpu::topk::MAX_K`: the caller composes it (a descending sort's first `k`, sorted).
///
/// Burn's own `topk` gives values in descending order (`float_topk`), and `topk_with_indices` is a
/// sort's composition in Burn's tensor API, not a backend method; neither is this contract.
pub fn top_k_ids<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    k: usize,
) -> Option<burn_tensor::Tensor<B, 2, burn_tensor::Int>> {
    let [rows, n] = x.dims();
    let fits = (1..=tt_kernels::sfpu::topk::MAX_K).contains(&k) && k <= n;
    if !fits || x.dtype() != DType::F32 {
        return None;
    }
    let made = card_op(
        "burn-tt:top_k_ids",
        [float(x.clone())?],
        [(&[rows, k], DType::I32)],
        move |[x]| {
            if !x.is_stored_f32() || !crate::server::supports_dram(x.device) {
                return None;
            }
            let _op = crate::report::enter("topk/ids", true);
            let d = plain_dram(x);
            let (id, dims) = crate::server::top_k_ids(x.device, d.buffer.id, rows, k);
            crate::report::made(true);
            let shape = burn_backend::Shape::new([rows, k]);
            Some([device_result_shaped(x.device, id, dims, shape, DType::I32)])
        },
    );
    made.map(|[ids]| ids.int())
}

/// The mask `[rows, cols block]` of an attention whose row `r` keeps the `k` best-scored of its blocks of `block`
/// positions, `scores` (`[rows, cols]`, F32, each at least 0) a score a block: `true` at a block whole in the row's
/// first `visible[r]` positions (`[rows, 1]`) that is not among the `k`, of equals the earliest kept, and at every
/// position from `visible[r]` on (`Session::unselected_positions`). Bit for bit the choice by a sort's `k`-th value,
/// its comparisons and a running count, each flag repeated `block` times, or the causal mask. `None` on another
/// backend or for a shape the op does not take (`tt_kernels::choice_mask::Choice::takes`): the caller composes it.
pub fn unselected_positions<B: burn_backend::Backend>(
    scores: &burn_tensor::Tensor<B, 2>,
    visible: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    k: usize,
    block: usize,
) -> Option<burn_tensor::Tensor<B, 2, burn_tensor::Bool>> {
    let [rows, cols] = scores.dims();
    let choice = tt_kernels::choice_mask::Choice { k, block };
    let fits = choice.takes(cols)
        && visible.dims() == [rows, 1]
        && scores.dtype() == DType::F32
        && visible.dtype() == DType::I32;
    if !fits {
        return None;
    }
    let (dtype, masked) = (DType::Bool(burn_backend::BoolStore::Native), cols * block);
    let made = card_op(
        "burn-tt:unselected_positions",
        [float(scores.clone())?, int(visible.clone())],
        [(&[rows, masked], dtype)],
        move |[x, seen]| {
            let device = x.device;
            let held = x.is_stored_f32() && device == seen.device;
            if !held || !crate::server::supports_dram(device) {
                return None;
            }
            let _op = crate::report::enter("unselected_positions", true);
            let (scores, seen) = (plain_dram(x), plain_dram(seen));
            let (id, dims) = crate::server::unselected_positions(
                device,
                scores.buffer.id,
                seen.buffer.id,
                [rows, cols],
                choice,
            );
            drop((scores, seen));
            crate::report::made(true);
            let shape = burn_backend::Shape::new([rows, masked]);
            Some([device_result_shaped(device, id, dims, shape, dtype)])
        },
    );
    made.map(|[mask]| mask.boolean())
}

/// `x` (`[1, n]`, F32) laid out `[ceil(n / cols), cols]` row-major (`cols` a multiple of 32), the
/// positions past `n` `fill`, on the card as one op (`Session::fold_row`): a wide row's tiles, which
/// hold one row of 32 each, folded into tiles that hold 32, with host work a few entries a row
/// where a reshape (a repack) builds one an element and a `cat`'s padding more. A sampled token's
/// logits laid out for its cut-offs (`tt_models::generate::choose`: a 200,058-token row is 6,252
/// tiles, folded 224). Bit for bit `cat([x, fill...]).reshape(..)`. `None` on another backend or
/// for a row it does not take (not a stored F32 row), for the caller to compose.
pub fn fold_row<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    cols: usize,
    fill: f32,
) -> Option<burn_tensor::Tensor<B, 2>> {
    let [one, n] = x.dims();
    if one != 1 || n == 0 || cols == 0 || cols % 32 != 0 || x.dtype() != DType::F32 {
        return None;
    }
    let rows = n.div_ceil(cols);
    let made = card_op(
        "burn-tt:fold_row",
        [float(x.clone())?],
        [(&[rows, cols], DType::F32)],
        move |[x]| {
            if !x.is_stored_f32() || !crate::server::supports_dram(x.device) {
                return None;
            }
            let d = plain_dram(x);
            if [d.buffer.rows, d.buffer.cols] != [1, n] {
                return None;
            }
            let _op = crate::report::enter("fold_row", true);
            let (id, dims) =
                crate::server::fold_row(x.device, d.buffer.id, [rows, cols], fill.to_bits());
            crate::report::made(true);
            let shape = burn_backend::Shape::new([rows, cols]);
            Some([device_result_shaped(x.device, id, dims, shape, DType::F32)])
        },
    );
    made.map(|[y]| y.float())
}
