//! `burn_tt::grouped_filter`: a dynamic causal filter of two taps over blocks of rows, as one op of
//! the card's (`Session::grouped_filter`, `tt_kernels::grouped_filter`).

use burn_backend::{Backend, Shape};
use burn_tensor::{DType, Tensor};
use tt_kernels::grouped_filter::GROUP;
use tt_kernels::tensor::Elem;

use super::card_op::{card_op_always, float, tt_device};
use super::{bfp_compute_input, device_result_shaped, plain_dram};
use crate::server::GroupedFilter;
use crate::storage::StorageFormat;
use crate::{TtBackend, TtTensor};

/// The columns that share a projected coefficient in [`grouped_filter`].
pub const FILTER_GROUP: usize = GROUP;

/// Whether `device` has [`grouped_filter`] over `cols` columns in blocks of `block` rows: a `burn-tt`
/// device with GDDR execution. What a caller asks before it lays the fixed coefficients as tile rows.
pub fn grouped_filter_on<B: Backend>(device: &B::Device, cols: usize, block: usize) -> bool {
    tt_kernels::grouped_filter::takes(cols, block)
        && tt_device::<B>(device).is_some_and(crate::server::supports_dram)
}

/// `y[i] = add[i] + (fixed0 + k0[i]) x[i] + (fixed1 + k1[i]) x[i - 1]` over the rows of `x`, the sum of
/// `parts` (one or two, `[1, t, cols]`), in blocks of `block` rows, the first of which has no row
/// before it. `projected` is `[t, _]` F32: tap `n`'s `k`, one for each [`FILTER_GROUP`] columns, are its columns from
/// `taps[n]` on, whole tiles. The fixed coefficients are `[32, cols]` F32, every row the same. The
/// result is `out`, F32 or BF16.
///
/// The performance contract, not bit for bit the ops composed (`tt_kernels::grouped_filter`). `None`
/// under the reference contract, where the device has no such op ([`grouped_filter_on`]), or a shape or
/// dtype is another.
pub fn grouped_filter<B: Backend>(
    parts: &[&Tensor<B, 3>],
    projected: &Tensor<B, 2>,
    taps: [usize; 2],
    fixed: [&Tensor<B, 2>; 2],
    add: Option<&Tensor<B, 3>>,
    block: usize,
    out: DType,
) -> Option<Tensor<B, 3>> {
    let first = parts.first()?;
    let dims @ [one, t, cols] = first.dims();
    let device = first.device();
    let reorders = tt_device::<B>(&device).is_some_and(crate::numerics::reorders);
    let [rows, width] = projected.dims();
    let takes = reorders
        && one == 1
        && t > 0
        && t % block.max(1) == 0
        && parts.len() <= 2
        && parts
            .iter()
            .all(|p| p.dims() == dims && p.dtype() == first.dtype())
        && matches!(
            (first.dtype(), parts.len()),
            (DType::F32, _) | (DType::BF16, 2)
        )
        && rows == t
        && taps
            .iter()
            .all(|k| k % 32 == 0 && k + cols / GROUP <= width)
        && projected.dtype() == DType::F32
        && fixed
            .iter()
            .all(|f| f.dims() == [32, cols] && f.dtype() == DType::F32)
        && add.is_none_or(|z| z.dims() == dims && z.dtype() == DType::F32)
        && matches!(out, DType::F32 | DType::BF16)
        && grouped_filter_on::<B>(&device, cols, block);
    if !takes {
        return None;
    }
    let shape = GroupedFilter {
        taps,
        add: add.is_some(),
        block,
        out: match out {
            DType::BF16 => Elem::BF16,
            _ => Elem::F32,
        },
    };
    let mut inputs = Vec::with_capacity(6);
    inputs.push(float(projected.clone())?);
    for f in fixed {
        inputs.push(float(f.clone())?);
    }
    for x in add.into_iter().chain(parts.iter().copied()) {
        inputs.push(float(x.clone())?);
    }
    let made = card_op_always("burn-tt:grouped_filter", inputs, [(&dims, out)], move |x| {
        [native(x, shape, dims, width, out)]
    });
    made.map(|[y]| y.float())
}

/// The op on the device: `inputs` the projected coefficients, the fixed ones, the stream added and the
/// parts, as `Engine::grouped_filter` takes them.
fn native(
    inputs: Vec<TtTensor>,
    shape: GroupedFilter,
    dims @ [_, t, cols]: [usize; 3],
    width: usize,
    out: DType,
) -> TtTensor {
    let _op = crate::report::enter("grouped_filter", true);
    let device = inputs[0].device;
    // Two parts are read in one format, F32, BF16 or BFP8; the rest is F32's.
    let first = 3 + usize::from(shape.add);
    let format = inputs[first].storage_format();
    let parts = inputs.len() == first + 2
        && matches!(format, StorageFormat::F32 | StorageFormat::Bfp8)
        && inputs[first + 1].storage_format() == format;
    let held: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(i, x)| {
            let x = if parts && i >= first {
                x
            } else {
                bfp_compute_input(x)
            };
            let dims = match i {
                0 => [t, width],
                1 | 2 => [32, cols],
                _ => [t, cols],
            };
            let flat = <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_reshape(
                x,
                Shape::new(dims),
            );
            plain_dram(&flat)
        })
        .collect();
    let ids: Vec<_> = held.iter().map(|d| d.buffer.id).collect();
    let (id, stored) = crate::server::grouped_filter(device, ids, shape, [t, cols]);
    crate::report::made(true);
    device_result_shaped(device, id, stored, Shape::new(dims), out)
}
