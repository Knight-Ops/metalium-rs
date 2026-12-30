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

/// The columns each row of `scores` (`[rows, cols]`, F32, each at least 0) leaves out when it keeps
/// its `k` best among its first `limits[r]` (`[rows, 1]`), of equals the earliest: `true` where a
/// column before the limit is left out (`Session::leave_out`, `tt_kernels::sfpu::choose`). Qwen4's
/// key groups (`tt_models::qwen4::qsa`), bit for bit the choice by a sort's `k`-th value, its
/// comparisons and a running count. `None` on another backend, for rows that are not whole tiles or
/// are wider than the op takes, or for `k` past 2,047: the caller composes it.
pub fn leave_out<B: burn_backend::Backend>(
    scores: &burn_tensor::Tensor<B, 2>,
    limits: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    k: usize,
) -> Option<burn_tensor::Tensor<B, 2, burn_tensor::Bool>> {
    let [rows, cols] = scores.dims();
    let fits = cols % 32 == 0
        && cols > 0
        && tt_kernels::sfpu::choose::tiles(cols) <= tt_kernels::sfpu::choose::MAX_TILES
        && (1..2048).contains(&k)
        && limits.dims() == [rows, 1]
        && scores.dtype() == DType::F32
        && limits.dtype() == DType::I32;
    if !fits {
        return None;
    }
    let dtype = DType::Bool(burn_backend::BoolStore::Native);
    let made = card_op(
        "burn-tt:leave_out",
        [float(scores.clone())?, int(limits.clone())],
        [(&[rows, cols], dtype)],
        move |[x, l]| {
            let device = x.device;
            if !x.is_stored_f32() || device != l.device || !crate::server::supports_dram(device) {
                return None;
            }
            let _op = crate::report::enter("leave_out", true);
            let (dx, dl) = (plain_dram(x), plain_dram(l));
            let (id, dims) =
                crate::server::leave_out(device, dx.buffer.id, dl.buffer.id, [rows, cols], k);
            drop((dx, dl));
            crate::report::made(true);
            let shape = burn_backend::Shape::new([rows, cols]);
            Some([device_result_shaped(device, id, dims, shape, dtype)])
        },
    );
    made.map(|[out]| out.boolean())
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
