//! The experts' combine: rows picked from a grouped product's dense rows, summed a
//! token at a time, and summed over the cards.

use super::card_op::{card_op, float, int};
use super::*;

/// Each card's own partial `t` (a tensor local to each card: the grouped experts' combine on
/// experts dealt by expert) summed over the cards, card 0's first, replicated after. On one card,
/// `t` itself. `None` where the backend is not the card's.
pub fn sum_cards<B: burn_backend::Backend>(
    t: &burn_tensor::Tensor<B, 2>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    if crate::tp::cards_of(t) < 2 {
        return Some(t.clone());
    }
    if t.dtype() != DType::F32 {
        return None;
    }
    let made = card_op(
        "burn-tt:sum_cards",
        [float(t.clone())?],
        [(&t.dims(), DType::F32)],
        |[a]| {
            let _op = crate::report::enter("sum_cards", true);
            let d = plain_dram(a);
            let (id, dims) = crate::server::sum_cards(a.device, d.buffer.id);
            crate::report::made(true);
            Some([device_result(a.device, id, dims)])
        },
    );
    made.map(|[y]| y.float())
}

/// Whether `d` holds a 32-bit datum an element.
fn words(d: &crate::tensor::DramRef) -> bool {
    d.buffer.storage == crate::storage::StorageFormat::F32
}

/// Rows of a product laid dense ([`matmul_grouped_dense`]) by resident `indices` (`[n]` I32, on
/// the card): `out[i] = table[indices[i]]`, `[n, cols]`, bit for bit the row a select from the
/// product's tiles gives (`Session::select_dense`; each pick one read of up to 2 KB). An index
/// outside the table's rows stops the mover (`DOMAIN`). `None` where the backend is not the card's
/// or the indices are not a resident I32 row.
pub fn select_dense<B: burn_backend::Backend>(
    table: &DenseRows<B>,
    indices: &burn_tensor::Tensor<B, 1, burn_tensor::Int>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    let ([n], table_dims @ [_, cols]) = (indices.dims(), table.dims());
    if n == 0 || indices.dtype() != DType::I32 {
        return None;
    }
    let made = card_op(
        "burn-tt:select_dense",
        [float(table.slots.clone())?, int(indices.clone())],
        [(&[n, cols], DType::F32)],
        move |[slots, idx]| {
            let device = slots.device;
            if !crate::server::supports_dram(device) || device != idx.device {
                return None;
            }
            let (ds, di) = (plain_dram(slots), plain_dram(idx));
            if !words(&ds) || !words(&di) || [di.buffer.rows, di.buffer.cols] != [1, n] {
                return None;
            }
            let _op = crate::report::enter("select_dense", true);
            let (id, dims) =
                crate::server::select_dense(device, ds.buffer.id, table_dims, di.buffer.id, n);
            crate::report::made(true);
            Some([device_result(device, id, dims)])
        },
    );
    made.map(|[y]| y.float())
}

/// The MoE combine as **one op** (`Session::combine_dense`;
/// `docs/guide/mixture-of-experts.md`): `out[i]` the sum, in pick order from the first, of the rows
/// `picks[i][0..k]` (I32 `[t, k]`, on the card) of a product laid dense
/// ([`matmul_grouped_dense`]), `[t, cols]`. Bit for bit [`select_dense`] of each pick column
/// added in order from the first (`float_add(sum, pick)`, F32), with no pick written out. An
/// index outside the table's rows stops the mover (`DOMAIN`). `None` where the backend is not the
/// card's or the picks are not a resident I32 `[t, k]` tensor of at most
/// `tt_kernels::tensor::COMBINE_PICKS_MAX` picks a row.
pub fn combine_dense<B: burn_backend::Backend>(
    table: &DenseRows<B>,
    picks: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    let ([t, k], table_dims @ [_, cols]) = (picks.dims(), table.dims());
    if t == 0 || k == 0 || k > tt_kernels::tensor::COMBINE_PICKS_MAX || picks.dtype() != DType::I32
    {
        return None;
    }
    let made = card_op(
        "burn-tt:combine_dense",
        [float(table.slots.clone())?, int(picks.clone())],
        [(&[t, cols], DType::F32)],
        move |[slots, picks]| {
            let device = slots.device;
            if !crate::server::supports_dram(device) || device != picks.device {
                return None;
            }
            let (ds, dp) = (plain_dram(slots), plain_dram(picks));
            if !words(&ds) || !words(&dp) || [dp.buffer.rows, dp.buffer.cols] != [t, k] {
                return None;
            }
            let _op = crate::report::enter("combine_dense", true);
            let (id, dims) =
                crate::server::combine_dense(device, ds.buffer.id, table_dims, dp.buffer.id, t);
            crate::report::made(true);
            Some([device_result(device, id, dims)])
        },
    );
    made.map(|[y]| y.float())
}
