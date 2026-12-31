//! Products whose rows are routed one by one to an expert's matrix.

use super::card_op::{card_op, float, int};
use super::*;
use crate::server::{BufferName, RoutedProduct};
use tt_kernels::tensor::Routed;

/// The most rows one [`matmul_routed`] takes at once with `b` as its weight:
/// `tt_kernels::tensor::ROUTED_ROWS_MAX` (one tile row), or on two cards 16
/// (`tt_kernels::tensor::DENSE_ROWS_MAX`: `down`'s halves of the rows cross in their dense form).
pub fn routed_rows_max<B: burn_backend::Backend, const D: usize>(
    b: &burn_tensor::Tensor<B, D>,
) -> usize {
    match crate::tp::cards_of(b) {
        0 | 1 => tt_kernels::tensor::ROUTED_ROWS_MAX,
        _ => tt_kernels::tensor::DENSE_ROWS_MAX,
    }
}

/// The columns of a product of rows of `ac` columns against `k` blocks of a `[br, bc]` matrix, `block`
/// tiles each (`mode`: of its columns, or of its rows); `None` where the two are not of such blocks.
pub(super) fn blocks_product(
    ac: usize,
    [br, bc]: [usize; 2],
    k: usize,
    block: usize,
    mode: Routed,
) -> Option<usize> {
    let whole = |n: usize| block > 0 && n % (32 * block) == 0;
    match mode {
        Routed::Columns => (br == ac && whole(bc)).then_some(k * block * 32),
        Routed::Rows => (whole(br) && ac == k * block * 32).then_some(bc),
    }
}

/// Whether `ar` rows from `row` on, at most a tile row of them, each have `k` blocks named in ids of
/// `[ir, ic]`.
fn rows_fit(ar: usize, [ir, ic]: [usize; 2], [row, k]: [usize; 2]) -> bool {
    (1..=tt_kernels::tensor::ROUTED_ROWS_MAX).contains(&ar)
        && row + ar <= ir
        && (1..=ic.min(32)).contains(&k)
}

/// `product` of `a` against the blocks of `b` that `ids` name, `b` read where it lies: charged to
/// `name`. `None` where the device has no GDDR execution or `b` lies transposed.
pub(super) fn product_by_ids(
    [a, b, ids]: &[TtTensor; 3],
    name: &'static str,
    product: impl FnOnce(TtDevice, [BufferName; 3]) -> (BufferName, [usize; 2]),
) -> Option<[TtTensor; 1]> {
    let device = a.device;
    if !crate::server::supports_dram(device) {
        return None;
    }
    let _op = crate::report::enter(name, true);
    let (da, db, di) = (plain_dram(a), b.to_dram(), plain_dram(ids));
    if db.transposed {
        return None;
    }
    let (id, dims) = product(device, [da.buffer.id, db.buffer.id, di.buffer.id]);
    crate::report::made(true);
    Some([device_result(device, id, dims)])
}

/// A routed product on the card as one op (`Session::matmul_routed`; `docs/guide/mixture-of-experts.md`):
/// `a` (one row, F32) against the blocks of the whole matrix `b` (`block` tiles each, columns or
/// rows, `mode`) that row `row` of `ids` (I32) names, its first `k` -- a mixture-of-experts
/// layer's `gate`/`up` (`[1, k block 32]`) or `down` (`[1, N]`), reading only the chosen experts'
/// weights, inside a trace. Bit for bit the dense product over the chosen blocks (the unchosen
/// ones adding exact zeros). `None` on another backend or a shape it does not take, for the caller
/// to compose.
///
/// `a` of `t` rows (at most `tt_kernels::tensor::ROUTED_ROWS_MAX`, a prompt chunk's or a batch's
/// tokens): row `i` of the `[t, n]` result is row `i` of `a` against the blocks of `ids`' row
/// `row + i`, bit for bit the one-row product of that row, in one op
/// (`docs/guide/mixture-of-experts.md`). On two cards with the experts dealt by expert,
/// `down`'s halves of the `t` rows cross as one exchange.
pub fn matmul_routed<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
) -> Option<burn_tensor::Tensor<B, 2>> {
    let [ar, ac] = a.dims();
    if !rows_fit(ar, ids.dims(), [row, k]) || a.dtype() != DType::F32 {
        return None;
    }
    let n = blocks_product(ac, b.dims(), k, block, mode)?;
    let of = RoutedProduct {
        row,
        k,
        block,
        mode,
        host: None,
    };
    let made = card_op(
        "burn-tt:matmul_routed",
        [float(a.clone())?, float(b.clone())?, int(ids.clone())],
        [(&[ar, n], DType::F32)],
        move |x| {
            product_by_ids(x, "matmul_routed", |device, [a, b, ids]| {
                crate::server::matmul_routed(device, a, b, ids, of)
            })
        },
    );
    made.map(|[y]| y.float())
}

/// [`matmul_routed`] with `B`'s expert blocks in read-only host memory pinned for the card
/// (`tt_kernels::session::Session::matmul_routed_host`,
/// `tt_isa::dm::record::GATHER_HOST`): `a` (one row, F32) against the host block of expert
/// `ids[row, r]` for each pick. `b` supplies geometry and packed format only; its GDDR bytes are
/// never read.
pub fn matmul_routed_host<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
    host: tt_kernels::tensor::HostWeight,
) -> Option<burn_tensor::Tensor<B, 2>> {
    let [ar, ac] = a.dims();
    if !rows_fit(ar, ids.dims(), [row, k]) || a.dtype() != DType::F32 {
        return None;
    }
    let n = blocks_product(ac, b.dims(), k, block, mode)?;
    let of = RoutedProduct {
        row,
        k,
        block,
        mode,
        host: Some(host),
    };
    let made = card_op(
        "burn-tt:matmul_routed_host",
        [float(a.clone())?, float(b.clone())?, int(ids.clone())],
        [(&[ar, n], DType::F32)],
        move |x| {
            product_by_ids(x, "matmul_routed_host", |device, [a, b, ids]| {
                crate::server::matmul_routed_host(device, a, b, ids, of)
            })
        },
    );
    made.map(|[y]| y.float())
}

/// [`matmul_routed`] of one `a` against two matrices of one shape (a mixture-of-experts layer's
/// `gate` and `up`) as **one joined op** (`Session::matmul_routed_many`;
/// `docs/guide/mixture-of-experts.md`): `a` packed once, each product's jobs its own, so each
/// result is bit for bit [`matmul_routed`]'s alone; the two share one launch and one barrier. On
/// two cards with the experts dealt by expert, each card runs its half of both as one op, its ids
/// remapped once. `None` where [`matmul_routed`] would be, or the matrices differ in shape.
pub fn matmul_routed_pair<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b0: &burn_tensor::Tensor<B, 2>,
    b1: &burn_tensor::Tensor<B, 2>,
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
) -> Option<[burn_tensor::Tensor<B, 2>; 2]> {
    let [ar, ac] = a.dims();
    if !rows_fit(ar, ids.dims(), [row, k])
        || b1.dims() != b0.dims()
        || b0.dtype() != b1.dtype()
        || a.dtype() != DType::F32
    {
        return None;
    }
    let n = blocks_product(ac, b0.dims(), k, block, mode)?;
    let of = RoutedProduct {
        row,
        k,
        block,
        mode,
        host: None,
    };
    let made = card_op(
        "burn-tt:matmul_routed_pair",
        [
            float(a.clone())?,
            float(b0.clone())?,
            float(b1.clone())?,
            int(ids.clone()),
        ],
        [(&[ar, n], DType::F32); 2],
        move |[a, b0, b1, ids]| {
            let device = a.device;
            if !crate::server::supports_dram(device) {
                return None;
            }
            let _op = crate::report::enter("matmul_routed", true);
            let da = plain_dram(a);
            let bs = [b0, b1].map(TtTensor::to_dram);
            let di = plain_dram(ids);
            if bs.iter().any(|b| b.transposed) {
                return None;
            }
            let made = crate::server::matmul_routed_many(
                device,
                da.buffer.id,
                bs.map(|b| b.buffer.id).to_vec(),
                di.buffer.id,
                of,
            );
            crate::report::made(true);
            let made: [_; 2] = made.try_into().expect("a product a matrix");
            Some(made.map(|(id, dims)| device_result(device, id, dims)))
        },
    );
    made.map(|ys| ys.map(super::card_op::Operand::float))
}
