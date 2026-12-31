//! Several element-wise ops as one, for the layers and the fusers.

use super::*;

/// `exp(lhs - rhs)` in one SFPU pass (`kind_sfpu::SUB_EXP`), bit for bit the two ops: a
/// softmax's numerator, `rhs` its rows' maximum. Burn's composition where the pass does not
/// apply.
pub fn float_sub_exp(
    lhs: FloatTensor<TtBackend>,
    rhs: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(
        tt_kernels::sfpu::ops::kind_sfpu::SUB_EXP,
        0.0,
        &lhs,
        Some(&rhs),
    ) {
        return t;
    }
    float_exp(float_sub(lhs, rhs))
}

/// `silu(x) * y` (`SILU_MUL`), or `x * sigmoid(x)` (`SILU`) without `y`, in one SFPU pass:
/// bit for bit `sigmoid(x)`, `float_mul(x, s)` and `float_mul(t, y)` on this backend, for
/// F32 operands of one shape where those run as SFPU ops (not the matrix element-wise
/// mode). `None` where they would not: the caller runs the separate ops, whose own paths
/// (widening, block-float storage, broadcasts) then apply.
pub fn float_silu_mul(x: &TtTensor, y: Option<&TtTensor>) -> Option<TtTensor> {
    use tt_kernels::sfpu::ops::kind_sfpu;
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32 && t.storage_format() == crate::storage::StorageFormat::F32
    };
    if !plain(x)
        || y.is_some_and(|y| !plain(y) || y.shape() != x.shape())
        || matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    let kind = if y.is_some() {
        kind_sfpu::SILU_MUL
    } else {
        kind_sfpu::SILU
    };
    device_eltwise(kind, 0.0, x, y)
}

/// Burn's `RmsNorm` without its scale, `x / sqrt(mean(x x) + eps)` over the last dimension,
/// as two ops: the statistic in one kernel (`tt_kernels::sfpu::norm`), then `float_div` by
/// it. Bit for bit `float_mul(x, x)`, `float_mean_dim`, `float_add_scalar(eps)`, `float_sqrt`
/// and `float_div` on this backend, where those run as SFPU ops on F32 (not the matrix
/// element-wise mode) and a row fits one job. `None` where they would not: the caller runs
/// the separate ops.
pub fn float_rms_norm(x: &TtTensor, eps: f32) -> Option<TtTensor> {
    let shape = x.shape().to_vec();
    let cols = *shape.last()?;
    if x.dtype() != DType::F32
        || x.storage_format() != crate::storage::StorageFormat::F32
        || shape.contains(&0)
        || !x.is_storable()
        || !crate::server::supports_dram(x.device)
        || matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
        || !norm::takes_width(x, cols, cols)
    {
        return None;
    }
    // The statistic and the division as one op where the session can
    // (`Session::rms_norm`), else the two: bit for bit either way.
    let d = plain_dram(x);
    let (id, dims) = crate::server::rms_norm(x.device, d.buffer.id, None, eps);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        DType::F32,
    ))
}
