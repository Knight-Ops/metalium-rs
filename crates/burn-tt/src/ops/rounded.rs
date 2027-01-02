//! Ops whose result's dtype is named, each one op on the card (the performance
//! contract's BF16 activations, ADR 0006): a model keeps its residual
//! stream and its arithmetic in F32 and hands its products BF16 `A` operands, rounded once where
//! they are made, the way Tenstorrent's own stack computes in FP32 in the registers and narrows
//! only at the pack.
//!
//! - [`rms_norm_as`]: `RmsNorm` with its scale, its F32 result rounded once to the named dtype --
//!   bit for bit `burn_tt::rms_norm(x, gamma).cast(dtype)`.
//! - [`silu_mul_as`]: `silu(gate) * up`, rounded once -- bit for bit the F32 composition then the
//!   cast.
//! - [`matmul_as`]: `x @ w` for a BF16 `x` and a logical F32 weight stored packed, an F32 result
//!   -- bit for bit `x.cast(F32) @ w` (Burn's own `matmul` gives the left operand's dtype, so a
//!   BF16 `x` would give a rounded BF16 product).
//!
//! - [`matmul_wide`]: `x @ w` over both operands' exact values (F32 or BF16), an F32 result -- bit
//!   for bit `x.cast(F32) @ w.cast(F32)`, `w` read where it lies, a transposed view included (a
//!   tied table's head, `last @ table^T`, reading the BF16 table its lookup reads).
//! - [`matmul_stored`]: [`matmul_as`] with a logical F32 result stored block-float, for a tensor
//!   whose bytes are moved more than they are read -- bit for bit the F32 product stored so.
//!
//! Each is exact against its composition, so a schedule's choice (ADR 0005), not a numeric one:
//! the rounding is the one the composition's cast makes, done in `Dst` before the pack. One differs:
//! the packer rounds a product's BF16 result under the performance contract, and takes ties away
//! from zero (`docs/guide/storage-formats.md`, "Where conversions happen"). `None` on a backend other
//! than `TtBackend` and `Tt`: the caller runs the composition.

use burn_backend::{DType, TensorMetadata};
use burn_tensor::Tensor;

use super::card_op::{card_op_always, float as operand, on_card};
use super::*;
use crate::storage::{BfpFormat, StorageFormat};
use crate::TtTensor;

mod gradients;

pub(crate) use gradients::{to, tracked_norm};

/// [`silu_mul_as`] on `TtBackend`: one SFPU pass (`SILU_MUL`) whose F32 result is rounded once to
/// `out` before its pack, where the F32 op runs as one SFPU pass on plain F32 operands of one
/// shape; else the F32 op (or its composition) then `cast_native`. Under the performance contract a
/// BF16 result comes from the shorter program (`sfpu::approx::kind::SILU_MUL`), whose error is a
/// seventeenth of the rounding's.
pub(crate) fn silu_mul_tt_as(x: TtTensor, y: TtTensor, out: DType) -> TtTensor {
    use tt_kernels::sfpu::ops::kind_sfpu;
    let _op = crate::report::enter("tt_silu_mul", true);
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32 && t.storage_format() == crate::storage::StorageFormat::F32
    };
    let native = (out != DType::F32
        && plain(&x)
        && plain(&y)
        && x.shape() == y.shape()
        && !matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        ))
    .then(|| {
        let short = out == DType::BF16
            && crate::numerics(x.device).is_ok_and(|n| n == crate::Numerics::Performance);
        let op = tt_kernels::tensor::Eltwise {
            kind: match short {
                true => tt_kernels::sfpu::approx::kind::SILU_MUL,
                false => kind_sfpu::SILU_MUL,
            },
            scalar: 0.0,
            scalar2: 0.0,
        };
        device_op_as(op, &x, Some(&y), None, Some(out))
    })
    .flatten();
    let made = native.unwrap_or_else(|| {
        let wide = float::float_silu_mul(&x, Some(&y)).unwrap_or_else(|| {
            use burn_backend::ops::{ActivationOps, FloatTensorOps};
            let s = TtBackend::sigmoid(x.clone());
            let t = TtBackend::float_mul(x, s);
            TtBackend::float_mul(t, y)
        });
        if wide.dtype() == out {
            wide
        } else {
            cast_native(wide, out)
        }
    });
    crate::report::made(true);
    made
}

/// [`matmul_as`] on `TtBackend`: `x @ w`, `x` `[.., m, k]` against `w` `[k, n]`, its result
/// `out`. A BF16 `x` against a logical F32 weight stored packed, with an F32 result, is one
/// product reading `x` as it lies ([`packed_weight_matmul_as`]); anything else is `x` cast to
/// `w`'s dtype, Burn's product, and that cast to `out`.
pub(crate) fn matmul_tt_as(x: TtTensor, w: TtTensor, out: DType) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    let _op = crate::report::enter("float_matmul", true);
    let made = packed_weight_matmul_as(&x, &w, out).unwrap_or_else(|| {
        let rank = x.shape().num_dims();
        let x = if x.dtype() == w.dtype() {
            x
        } else {
            cast_native(x, w.dtype())
        };
        let mut at = vec![1; rank.saturating_sub(2)];
        at.extend_from_slice(&w.shape().to_vec());
        let w = TtBackend::float_reshape(w, at.into());
        let product = TtBackend::float_matmul(x, w);
        if product.dtype() == out {
            product
        } else {
            cast_native(product, out)
        }
    });
    crate::report::made(true);
    made
}

/// [`matmul_stored`] on `TtBackend`: BFP8 a product packs itself; another format is stored of the
/// F32 product.
fn matmul_tt_stored(x: TtTensor, w: TtTensor, format: BfpFormat) -> TtTensor {
    let _op = crate::report::enter("float_matmul", true);
    let packed = (format == BfpFormat::Bfp8)
        .then(|| packed_weight_matmul_into(&x, &w, Elem::BFP8))
        .flatten();
    let made = packed.unwrap_or_else(|| {
        matmul_tt_as(x, w, DType::F32).with_storage(match format {
            BfpFormat::Bfp8 => StorageFormat::Bfp8,
            BfpFormat::Bfp4 => StorageFormat::Bfp4,
            BfpFormat::Bfp2 => StorageFormat::Bfp2,
        })
    });
    crate::report::made(true);
    made
}

/// [`matmul_wide`] on `TtBackend`: one product over both operands' values with an F32 result
/// ([`wide_matmul`]), else the composition of the widened operands.
pub(crate) fn matmul_tt_wide(x: TtTensor, w: TtTensor) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    let _op = crate::report::enter("float_matmul", true);
    let made = wide_matmul(&x, &w).unwrap_or_else(|| {
        let widen = |t: TtTensor| {
            if t.dtype() == DType::F32 {
                t
            } else {
                cast_native(t, DType::F32)
            }
        };
        let rank = x.shape().num_dims();
        let mut at = vec![1; rank.saturating_sub(2)];
        at.extend_from_slice(&w.shape().to_vec());
        let w = TtBackend::float_reshape(widen(w), at.into());
        TtBackend::float_matmul(widen(x), w)
    });
    crate::report::made(true);
    made
}

/// What an op here computes.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// `rms_norm(x, gamma)` with this `eps`.
    Norm(f32),
    SiluMul,
    Matmul,
    /// [`matmul_wide`]: an F32 result over both operands' exact values.
    MatmulWide,
    /// [`matmul_stored`]: an F32 result in this storage.
    MatmulStored(BfpFormat),
}

fn run(kind: Kind, a: TtTensor, b: TtTensor, out: DType) -> TtTensor {
    match kind {
        Kind::Norm(eps) => norm::rms_norm_tt_as(a, b, eps, out),
        Kind::SiluMul => silu_mul_tt_as(a, b, out),
        Kind::Matmul => matmul_tt_as(a, b, out),
        Kind::MatmulWide => matmul_tt_wide(a, b),
        Kind::MatmulStored(format) => matmul_tt_stored(a, b, format),
    }
}

/// `kind` on `a` and `b` as one op on `TtBackend` or `Tt`, its result of `dims` and `out`, and on
/// `Autodiff` over either that op with its gradients ([`gradients`]); `None` on any other backend.
fn rounded<B: burn_backend::Backend, const D: usize, const E: usize>(
    kind: Kind,
    a: &Tensor<B, D>,
    b: &Tensor<B, E>,
    dims: [usize; D],
    out: DType,
) -> Option<Tensor<B, D>> {
    if !on_card::<B>() {
        return gradients::tracked(kind, a, b, dims, out);
    }
    let eps = match kind {
        Kind::Norm(eps) => eps.to_bits(),
        _ => 0,
    };
    let made = card_op_always(
        format_args!("tt_rounded:{kind:?}:{eps:08x}:{out:?}"),
        [operand(a.clone())?, operand(b.clone())?],
        [(&dims, out)],
        move |[a, b]| [run(kind, a, b, out)],
    );
    made.map(|[y]| y.float())
}

/// The dims of `x @ w`, `w` a matrix; `None` where their extents do not meet.
fn product_dims<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    w: &Tensor<B, 2>,
) -> Option<[usize; D]> {
    let ([k, n], mut dims) = (w.dims(), x.dims());
    if D < 2 || dims[D - 1] != k {
        return None;
    }
    dims[D - 1] = n;
    Some(dims)
}

/// Burn's `RmsNorm` with its scale over the last dimension (`burn_tt::rms_norm`), its F32 result
/// rounded once to `dtype`: bit for bit `rms_norm(x, gamma, eps).cast(dtype)`, as one op on
/// `TtBackend` and `Tt` (a decode row's one op; more rows the statistic, the division and the
/// scale, the last rounding). For F32 `x` and `gamma`; `None` for others, and on any other backend.
pub fn rms_norm_as<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    gamma: &Tensor<B, 1>,
    eps: f64,
    dtype: DType,
) -> Option<Tensor<B, D>> {
    if (x.dtype(), gamma.dtype()) != (DType::F32, DType::F32) {
        return None;
    }
    rounded(Kind::Norm(eps as f32), x, gamma, x.dims(), dtype)
}

/// `silu(gate) * up` on F32 operands of one shape, its F32 result rounded once to `dtype`: bit
/// for bit `(silu(gate) * up).cast(dtype)`, as one op on `TtBackend` and `Tt` (a BF16 result under
/// the performance contract: within `tt_kernels::sfpu::approx::SILU_MUL_APPROX_BOUND` of it before
/// the rounding). `None` for other
/// operands, and on any other backend.
pub fn silu_mul_as<B: burn_backend::Backend, const D: usize>(
    gate: &Tensor<B, D>,
    up: &Tensor<B, D>,
    dtype: DType,
) -> Option<Tensor<B, D>> {
    if (gate.dtype(), up.dtype()) != (DType::F32, DType::F32) || gate.shape() != up.shape() {
        return None;
    }
    rounded(Kind::SiluMul, gate, up, gate.dims(), dtype)
}

/// `x @ w` (`x` `[.., m, k]`, `w` `[k, n]`, a linear layer's weight) as the product of `x`'s values
/// in `w`'s dtype, its result `dtype`: bit for bit `x.cast(w.dtype()).matmul(w).cast(dtype)`, but
/// for a BF16 result's ties under the performance contract (the module's documentation). A
/// BF16 `x` against a logical F32 weight stored packed, with an F32 result, is one product that
/// reads `x` as it lies. `None` on any other backend, and for a `w` of another rank or `k`.
pub fn matmul_as<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    w: &Tensor<B, 2>,
    dtype: DType,
) -> Option<Tensor<B, D>> {
    rounded(Kind::Matmul, x, w, product_dims(x, w)?, dtype)
}

/// `x @ w` as [`matmul_as`] makes it in F32, held as `format` ([`crate::storage`]): bit for bit
/// `matmul_as(x, w, F32).with_storage(format)`. A BFP8 result of a product streamed over its weight
/// ([`packs_bfp8`]) is packed as it is made. `None` as [`matmul_as`]'s.
///
/// An op that reads storage widens it, and one of two operands so held makes its result so
/// ([`crate::storage`]): [`crate::sum_norm_add`] reads two such parts as they lie, with an F32 result.
pub fn matmul_stored<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    w: &Tensor<B, 2>,
    format: BfpFormat,
) -> Option<Tensor<B, D>> {
    let kind = Kind::MatmulStored(format);
    rounded(kind, x, w, product_dims(x, w)?, DType::F32)
}

/// Whether a product of `rows` rows packs a BFP8 result as it is made, given a weight it streams
/// over (stored BFP8, a BF16 `x`): of fewer rows, [`matmul_stored`] converts the F32 product.
pub fn packs_bfp8(rows: usize) -> bool {
    tt_kernels::matmul::weight_stream::takes_rows(rows)
}

/// `x @ w` (`x` `[.., m, k]`, `w` `[k, n]`) over both operands' exact values -- each F32 or BF16 --
/// with an F32 result: bit for bit `x.cast(F32).matmul(w.cast(F32))`, as one product on
/// `TtBackend` and `Tt` that reads `w` where it lies, a transposed view included. What a tied
/// table's head is (`last @ table^T`) when the table is stored once, BF16, for its lookup and its
/// head. `None` for other dtypes, a `w` of another `k`, and on any other backend.
pub fn matmul_wide<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    w: &Tensor<B, 2>,
) -> Option<Tensor<B, D>> {
    let exact = |d: DType| matches!(d, DType::F32 | DType::BF16);
    if !exact(x.dtype()) || !exact(w.dtype()) {
        return None;
    }
    rounded(Kind::MatmulWide, x, w, product_dims(x, w)?, DType::F32)
}

/// Whether `B`'s attention takes an F32 query over BF16 keys and values (a BF16 KV cache) with an
/// F32 result, bit for bit the attention of the widened keys and values, reading them where they
/// lie (`TtBackend` and `Tt`: `burn_tt::ops::module::attention`). Elsewhere a caller widens them
/// first: Burn's attention takes operands of one dtype.
pub fn attention_wide<B: burn_backend::Backend>() -> bool {
    on_card::<B>()
}
