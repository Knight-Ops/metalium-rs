//! Burn's integer tensor ops.

pub use super::index::{int_gather_nd, int_scatter_nd};
pub use super::int_matmul::int_matmul;
pub use super::scan::{int_cummax, int_cummin, int_cumprod, int_cumsum};
pub use super::sort::{int_argsort, int_argtopk, int_sort, int_sort_with_indices, int_topk};
use super::*;
use burn_backend::{BoolDType, Scalar};
use num_traits::ToPrimitive;
use tt_kernels::sfpu::reduce::ReduceOp;
use tt_kernels::sfpu::SfpuOp;

kinds::moves_words! {
    empty: int_empty, swap_dims: int_swap_dims;
    int_device, int_to_device, int_into_data, int_expand, int_flip, int_unfold, int_transpose,
    int_repeat_dim, int_slice, int_slice_assign, int_gather, int_select, int_scatter_add,
    int_select_add,
}
kinds::moves_plain_words! {
    empty: int_empty;
    int_swap_dims, int_permute, int_reshape, int_cat,
}

/// `kind` of two tensors, one of which may be a row, a column or a block of the other's.
fn binary(op: &str, kind: SfpuOp, lhs: &TtTensor, rhs: &TtTensor) -> TtTensor {
    device_eltwise(kind, 0.0, lhs, Some(rhs)).unwrap_or_else(|| {
        let operands = format_args!("lhs=({}), rhs=({})", context(lhs), context(rhs));
        fail(op, operands)
    })
}

/// `kind` of a tensor and a scalar, which wraps to I32 as Flex's `as i32` does.
fn with_scalar(op: &str, kind: SfpuOp, lhs: &TtTensor, rhs: Scalar) -> TtTensor {
    let Some(value) = rhs.to_i64() else {
        let why = format_args!("lhs=({}), rhs={rhs:?} is not an integer", context(lhs));
        fail(op, why)
    };
    let bits = value as i32 as u32;
    device_eltwise(kind, f32::from_bits(bits), lhs, None).unwrap_or_else(|| fail(op, context(lhs)))
}

/// `name KIND, name_scalar KIND_S;`: an operation of two tensors, and of a tensor and a scalar.
macro_rules! arithmetic {
    ($($name:ident $kind:ident, $scalar:ident $scalar_kind:ident;)*) => {$(
        pub fn $name(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
            binary(stringify!($name), kind_sfpu::$kind, &lhs, &rhs)
        }
        pub fn $scalar(lhs: TtTensor, rhs: Scalar) -> TtTensor {
            with_scalar(stringify!($scalar), kind_sfpu::$scalar_kind, &lhs, rhs)
        }
    )*};
}
arithmetic! {
    int_add INT_ADD, int_add_scalar INT_ADD_S;
    int_sub INT_SUB, int_sub_scalar INT_SUB_S;
    int_mul INT_MUL, int_mul_scalar INT_MUL_S;
    int_div INT_DIV, int_div_scalar INT_DIV_S;
    int_remainder INT_REM, int_remainder_scalar INT_REM_S;
    bitwise_and INT_AND, bitwise_and_scalar INT_AND_S;
    bitwise_or INT_OR, bitwise_or_scalar INT_OR_S;
    bitwise_xor INT_XOR, bitwise_xor_scalar INT_XOR_S;
    bitwise_left_shift INT_SHL, bitwise_left_shift_scalar INT_SHL_S;
    bitwise_right_shift INT_SHR, bitwise_right_shift_scalar INT_SHR_S;
}

/// As [`arithmetic`], a comparison: its result a bool tensor.
macro_rules! comparison {
    ($($name:ident $kind:ident, $elem:ident $elem_kind:ident;)*) => {$(
        pub fn $name(lhs: TtTensor, rhs: TtTensor, out_dtype: BoolDType) -> TtTensor {
            let out = binary(stringify!($name), kind_sfpu::$kind, &lhs, &rhs);
            retyped(out, out_dtype.into())
        }
        pub fn $elem(lhs: TtTensor, rhs: Scalar, out_dtype: BoolDType) -> TtTensor {
            let out = with_scalar(stringify!($elem), kind_sfpu::$elem_kind, &lhs, rhs);
            retyped(out, out_dtype.into())
        }
    )*};
}
comparison! {
    int_equal INT_EQ, int_equal_elem INT_EQ_S;
    int_greater INT_GT, int_greater_elem INT_GT_S;
    int_greater_equal INT_GE, int_greater_equal_elem INT_GE_S;
    int_lower INT_LT, int_lower_elem INT_LT_S;
    int_lower_equal INT_LE, int_lower_equal_elem INT_LE_S;
}

pub fn bitwise_not(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_NOT, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("bitwise_not", context(&tensor)))
}

fn reduce_integer(tensor: TtTensor, dim: Option<usize>, op: ReduceOp) -> TtTensor {
    if let Some(dim) = dim {
        return float::device_reduce_ungated(&tensor, op, dim)
            .unwrap_or_else(|| fail("integer reduction", context(&tensor)));
    }
    let count = tensor.shape().num_elements();
    let packed = repack_shape(&tensor, vec![1, count]);
    let out = float::device_reduce_ungated(&packed, op, 1)
        .unwrap_or_else(|| fail("integer reduction", context(&tensor)));
    repack_shape(&out, vec![1])
}

pub fn int_sum(tensor: TtTensor) -> TtTensor {
    reduce_integer(tensor, None, ReduceOp::SumI32)
}

pub fn int_sum_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(tensor, Some(dim), ReduceOp::SumI32)
}

pub fn int_mean_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    let count = i32::try_from(tensor.shape()[dim]).unwrap_or(0);
    if count == 0 {
        let why = format_args!("{}, dim={dim}: an axis of 1..=i32::MAX", context(&tensor));
        fail("int_mean_dim", why);
    }
    int_div_scalar(int_sum_dim(tensor, dim), count.into())
}

pub fn int_prod(tensor: TtTensor) -> TtTensor {
    reduce_integer(tensor, None, ReduceOp::ProdI32)
}

pub fn int_prod_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(tensor, Some(dim), ReduceOp::ProdI32)
}

pub fn int_min_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(tensor, Some(dim), ReduceOp::MinI32)
}

pub fn int_max_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(tensor, Some(dim), ReduceOp::MaxI32)
}

pub fn int_from_data(data: TensorData, device: &TtDevice) -> TtTensor {
    if data.dtype != DType::I32 {
        fail("int_from_data", context(&data));
    }
    TtTensor::new(HostBuffer::from_data(data), *device)
}

pub fn int_empty(shape: burn_backend::Shape, device: &TtDevice, dtype: IntDType) -> TtTensor {
    if DType::from(dtype) != DType::I32 {
        fail(
            "int_empty",
            format_args!("shape={shape:?}, dtype={dtype:?}"),
        );
    }
    native_zeros(shape.clone(), device, dtype.into())
        .unwrap_or_else(|| int_from_data(TensorData::zeros::<i32, _>(shape), device))
}

pub fn int_random(
    shape: burn_backend::Shape,
    distribution: burn_backend::Distribution,
    device: &TtDevice,
    dtype: IntDType,
) -> TtTensor {
    if DType::from(dtype) != DType::I32 {
        fail(
            "int_random",
            format_args!("shape={shape:?}, dtype={dtype:?}"),
        );
    }
    if let Some(out) = native_random(
        &shape,
        crate::random::int_draw(distribution),
        device,
        DType::I32,
    ) {
        return out;
    }
    int_from_data(crate::random::int(*device, shape, distribution), device)
}

/// `as f32` on the device where the data is (`kind_sfpu::I32_TO_F32`,
/// exact); other float dtypes are unsupported.
pub fn int_into_float(
    tensor: IntTensor<TtBackend>,
    out_dtype: burn_backend::FloatDType,
) -> FloatTensor<TtBackend> {
    if matches!(
        DType::from(out_dtype),
        DType::F32 | DType::BF16 | DType::F16
    ) {
        if let Some(t) = device_eltwise(kind_sfpu::I32_TO_F32, 0.0, &tensor, None) {
            return cast_native(t, DType::from(out_dtype));
        }
    }
    fail(
        "int_into_float",
        format_args!("tensor=({})", context(&tensor)),
    )
}

/// First index of the maximum along `dim`.
pub fn int_argmax(tensor: TtTensor, dim: usize) -> TtTensor {
    int_argextreme(tensor, dim, false)
}

/// First index of the minimum along `dim`.
pub fn int_argmin(tensor: TtTensor, dim: usize) -> TtTensor {
    int_argextreme(tensor, dim, true)
}

/// First index of the signed extreme of an I32 tensor along `dim`. The
/// extreme comes from the exact integer reduction, an integer comparison
/// marks the other elements, and the first unmarked index is the minimum of
/// the negated positions (exact in F32 for an axis up to 2^23, the bound
/// `float_argmax` keeps). The comparison is on the integers themselves, never
/// on a float image of them (an I32 above 2^24 has no exact one). Index
/// metadata is the only host-built input.
fn int_argextreme(tensor: TtTensor, dim: usize, minimum: bool) -> TtTensor {
    let op = if minimum { "int_argmin" } else { "int_argmax" };
    let shape = tensor.shape().to_vec();
    if tensor.dtype() != DType::I32
        || shape.is_empty()
        || dim >= shape.len()
        || shape[dim] == 0
        || shape[dim] > 8_388_608
        || !tensor.is_storable()
        || !crate::server::supports_dram(tensor.device)
    {
        fail(op, format_args!("{}, dim={dim}", context(&tensor)));
    }
    if shape.len() > 2 {
        let packed = pack_axis(&tensor, dim).unwrap_or_else(|| fail(op, context(&tensor)));
        let selected = int_argextreme(packed, 1, minimum);
        let mut output = shape;
        output[dim] = 1;
        return repack_shape(&selected, output);
    }
    let axis = if shape.len() == 1 { 1 } else { dim };
    let dims = tensor.stored().expect("matrix");
    let tensor = reshaped(tensor, burn_backend::Shape::new(dims));
    let extreme = if minimum {
        crate::ops::int::int_min_dim(tensor.clone(), axis)
    } else {
        crate::ops::int::int_max_dim(tensor.clone(), axis)
    };
    let indices = (0..dims[0] * dims[1])
        .map(|i| {
            let index = if axis == 1 { i % dims[1] } else { i / dims[1] };
            (-(index as f32)).to_bits()
        })
        .collect();
    let id = crate::server::metadata(tensor.device, indices, dims, Elem::F32);
    let indices = device_result(tensor.device, id, dims);
    let unequal = device_eltwise(kind_sfpu::INT_NE, 0.0, &tensor, Some(&extreme))
        .unwrap_or_else(|| fail(op, context(&tensor)));
    let candidate = device_eltwise(
        kind_sfpu::MASK_FILL,
        f32::NEG_INFINITY,
        &indices,
        Some(&unequal),
    )
    .unwrap_or_else(|| fail(op, context(&tensor)));
    let best = crate::ops::float::float_max_dim(candidate, axis);
    let positive = crate::ops::float::float_neg(best);
    let index = device_eltwise(kind_sfpu::INDEX_TO_I32, 0.0, &positive, None)
        .unwrap_or_else(|| fail(op, context(&tensor)));
    let mut output = shape;
    output[dim] = 1;
    reshaped(index, burn_backend::Shape::from(output))
}

/// `mask ? value : tensor` as one raw-word predicated move: denormal and NaN bit patterns and
/// `i32::MIN` survive.
pub fn int_mask_where(tensor: TtTensor, mask: TtTensor, value: TtTensor) -> TtTensor {
    mask_where_native(
        "int_mask_where",
        kind_sfpu::INT_MASK_WHERE,
        tensor,
        mask,
        value,
    )
}

/// `mask ? value : tensor` with `value` wrapped to I32 as Flex's `as i32` does and carried
/// as its raw bits: every I32 value, `16777217` and `i32::MIN` included, is filled exactly.
pub fn int_mask_fill(tensor: TtTensor, mask: TtTensor, value: Scalar) -> TtTensor {
    let Some(v) = value.to_i64() else {
        fail(
            "int_mask_fill",
            format_args!(
                "tensor=({}), mask=({}), value={value:?} is not an integer",
                context(&tensor),
                context(&mask)
            ),
        )
    };
    mask_fill_native(
        "int_mask_fill",
        kind_sfpu::INT_MASK_FILL,
        v as i32 as u32,
        tensor,
        mask,
    )
}

/// Wrapping absolute value in the integer ALU: `i32::MIN` stays `i32::MIN`, as Flex's
/// `wrapping_abs`.
pub fn int_abs(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_ABS, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("int_abs", context(&tensor)))
}

/// I32 to I32 is the tensor itself (as Flex); every other width is not stored on the
/// device and fails naming both dtypes.
pub fn int_cast(tensor: TtTensor, dtype: IntDType) -> TtTensor {
    if tensor.dtype() == DType::I32 && DType::from(dtype) == DType::I32 {
        return tensor;
    }
    fail(
        "int_cast",
        format_args!(
            "{}, target dtype={:?}: the device stores I32 only",
            context(&tensor),
            DType::from(dtype)
        ),
    )
}
