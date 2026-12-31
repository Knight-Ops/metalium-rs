//! `burn_tt::sum_norm_add`: what lies between two products of a decoder with sandwich norms, as one
//! op of the card's (`Session::sum_norm_add`, `tt_kernels::sandwich`).

use burn_backend::{Backend, Shape};
use burn_tensor::{DType, Tensor};
use tt_kernels::tensor::Elem;

use super::card_op::{card_op_always, float, tt_device};
use super::{bfp_compute_input, device_result_shaped, plain_dram};
use crate::storage::StorageFormat;
use crate::{TtBackend, TtTensor};

/// A scale an RMSNorm multiplies by, `[32, cols]` F32 and every row the same (a tile row, as the
/// card's op reads it), and its epsilon.
#[derive(Clone, Copy, Debug)]
pub struct NormScale<'a, B: Backend> {
    pub scale: &'a Tensor<B, 2>,
    pub eps: f64,
}

/// A stream after [`sum_norm_add`].
#[derive(Clone, Debug)]
pub struct StreamSum<B: Backend> {
    /// The stream with the norm of the parts' sum added.
    pub sum: Tensor<B, 3>,
    /// The next norm of `sum`, where it was asked for.
    pub normed: Option<Tensor<B, 3>>,
}

/// Whether `device` has [`sum_norm_add`] over streams of `cols` columns: a `burn-tt` device with GDDR
/// execution. What a caller asks before it lays its scales as tile rows.
pub fn sum_norm_add_on<B: Backend>(device: &B::Device, cols: usize) -> bool {
    tt_kernels::sandwich::takes(cols)
        && tt_device::<B>(device).is_some_and(crate::server::supports_dram)
}

/// `y = x + rms_norm(a + b) scale` over streams `[n, t, cols]`, and with `then` (the next norm and
/// the dtype its product reads, F32 or BF16) `rms_norm(y) scale`: the performance contract, not bit
/// for bit the ops composed (`tt_kernels::sandwich`). The parts F32 or both BF16, `x` F32; two F32
/// parts stored BFP8 ([`crate::matmul_stored`]) are read as they lie. `None`
/// under the reference contract, where the device has no such op ([`sum_norm_add_on`]), or a shape
/// or dtype is another.
pub fn sum_norm_add<B: Backend>(
    [a, b]: [&Tensor<B, 3>; 2],
    norm: NormScale<'_, B>,
    x: &Tensor<B, 3>,
    then: Option<(NormScale<'_, B>, DType)>,
) -> Option<StreamSum<B>> {
    let dims = x.dims();
    let [n, t, cols] = dims;
    let device = x.device();
    let reorders = tt_device::<B>(&device).is_some_and(crate::numerics::reorders);
    let scaled =
        |s: &NormScale<'_, B>| s.scale.dims() == [32, cols] && s.scale.dtype() == DType::F32;
    let takes = reorders
        && n * t > 0
        && a.dims() == dims
        && b.dims() == dims
        && a.dtype() == b.dtype()
        && matches!(a.dtype(), DType::F32 | DType::BF16)
        && x.dtype() == DType::F32
        && scaled(&norm)
        && then
            .as_ref()
            .is_none_or(|(s, out)| scaled(s) && matches!(out, DType::F32 | DType::BF16))
        && sum_norm_add_on::<B>(&device, cols);
    if !takes {
        return None;
    }
    let mut inputs = Vec::with_capacity(5);
    for t in [a, b, x] {
        inputs.push(float(t.clone())?);
    }
    inputs.push(float(norm.scale.clone())?);
    let Some((next, dtype)) = then else {
        let eps = [norm.eps as f32, 0.0];
        let made = card_op_always(ID, inputs, [(&dims, DType::F32)], move |x| {
            exactly(native(x, eps, dims, None))
        });
        return made.map(|[sum]| StreamSum {
            sum: sum.float(),
            normed: None,
        });
    };
    inputs.push(float(next.scale.clone())?);
    let eps = [norm.eps as f32, next.eps as f32];
    let outputs = [(&dims[..], DType::F32), (&dims[..], dtype)];
    let made = card_op_always(ID, inputs, outputs, move |x| {
        exactly(native(x, eps, dims, Some(dtype)))
    });
    made.map(|[sum, normed]| StreamSum {
        sum: sum.float(),
        normed: Some(normed.float()),
    })
}

const ID: &str = "burn-tt:sum_norm_add";

fn exactly<const M: usize>(made: Vec<TtTensor>) -> [TtTensor; M] {
    made.try_into().expect("the sum, and its norm if asked for")
}

/// The op on the device: `inputs` the parts, the stream, the scale and the next norm's.
fn native(
    inputs: Vec<TtTensor>,
    eps: [f32; 2],
    dims @ [n, t, cols]: [usize; 3],
    out: Option<DType>,
) -> Vec<TtTensor> {
    let _op = crate::report::enter("sum_norm_add", true);
    let device = inputs[0].device;
    // The parts are read in one format, F32, BF16 or BFP8; the rest is F32's.
    let format = inputs[0].storage_format();
    let parts = matches!(format, StorageFormat::F32 | StorageFormat::Bfp8)
        && inputs[1].storage_format() == format;
    let held: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(i, x)| {
            let x = if parts && i < 2 {
                x
            } else {
                bfp_compute_input(x)
            };
            let rows = if i < 3 { n * t } else { 32 };
            let flat = <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_reshape(
                x,
                Shape::new([rows, cols]),
            );
            plain_dram(&flat)
        })
        .collect();
    let ids: Vec<_> = held.iter().map(|d| d.buffer.id).collect();
    let then = out.map(|dtype| match dtype {
        DType::BF16 => Elem::BF16,
        _ => Elem::F32,
    });
    let made = crate::server::sum_norm_add(device, ids, eps, then, [n * t, cols]);
    crate::report::made(true);
    let dtypes = std::iter::once(DType::F32).chain(out);
    made.into_iter()
        .zip(dtypes)
        .map(|((id, stored), dtype)| {
            device_result_shaped(device, id, stored, Shape::new(dims), dtype)
        })
        .collect()
}
