//! RMSNorm with its scale as one op (`Session::rms_norm` with `gamma`), for a model to call where
//! burn-fusion's blocks keep a fuser from seeing the scale: Burn's `RmsNorm::forward` multiplies
//! by `gamma.unsqueeze()`, a `Reshape` of a tensor the norm's chain never read, which burn-fusion
//! puts in a block of its own, so on `Tt` the product by `gamma` was an op after the norm. One op
//! on a decode row here, bit for bit the composition `(x / sqrt(mean(x x) + eps)) * gamma`.

use burn_backend::DType;

use super::*;
use crate::TtTensor;

/// Norms scaled inside the norm's op since the process started ([`rms_norm_count`]).
static NATIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many RMSNorms have run with their scale as one native call in this process: what a gate
/// reads to see the op taken on `Tt`, whose fusion stream runs off the caller's thread.
/// Dev-facing.
#[doc(hidden)]
pub fn rms_norm_count() -> u64 {
    NATIVE.load(std::sync::atomic::Ordering::SeqCst)
}

/// `x / sqrt(mean(x x) + eps) * gamma` for a single row `x` (F32, `[.., 1, cols]`, `gamma`
/// `[cols]`) as one call (`Session::rms_norm` with `gamma`: one op on a decode row), where the
/// unscaled norm runs natively ([`float::float_rms_norm`]'s conditions) and `gamma` is a plain F32
/// row; also a decode step's heads (up to 32 rows of up to 256 columns,
/// `tt_kernels::session::row_stat_apply_fits`), one op there too. `None` otherwise (more rows gain
/// little: the caller composes the norm's op and the product).
pub(crate) fn rms_norm_native(x: &TtTensor, gamma: &TtTensor, eps: f32) -> Option<TtTensor> {
    rms_norm_native_as(x, gamma, eps, DType::F32)
}

/// [`rms_norm_native`] with its result as `out`: BF16 rounds the F32 norm once on the card before
/// its BF16 pack (`Session::rms_norm_as`), bit for bit the norm then `cast_native(.., BF16)`. A
/// BF16 result takes any number of rows as one call: the norm's last op rounds, whichever runs
/// (a decode row's one op, or the statistic, the division and the scale).
pub(crate) fn rms_norm_native_as(
    x: &TtTensor,
    gamma: &TtTensor,
    eps: f32,
    out: DType,
) -> Option<TtTensor> {
    let shape = x.shape().to_vec();
    let cols = *shape.last()?;
    // A BF16 result takes any rows; an F32 one a single row, or the rows the session runs as one
    // op with their statistic (a decode step's heads, `tt_kernels::session::row_stat_apply_fits`),
    // where the composition would be the statistic, the division and the scale's product apart.
    let rows = shape.iter().product::<usize>() / cols.max(1);
    let rows_any = match out {
        DType::F32 => {
            tt_kernels::session::row_stat_apply()
                && tt_kernels::session::row_stat_apply_fits(rows, cols)
        }
        DType::BF16 => true,
        _ => return None,
    };
    if gamma.dtype() != DType::F32
        || gamma.storage_format() != crate::storage::StorageFormat::F32
        || gamma.shape().num_elements() != cols
        || x.device != gamma.device
        || !gamma.is_storable()
        || !norm_takes_rows(x, cols, rows_any)
    {
        return None;
    }
    let (d, g) = (plain_dram(x), plain_dram(gamma));
    if [g.buffer.rows, g.buffer.cols] != [1, cols] || d.buffer.cols != cols || d.transposed {
        return None;
    }
    let (id, dims) = crate::server::rms_norm_as(
        x.device,
        d.buffer.id,
        Some(g.buffer.id),
        eps,
        out == DType::BF16,
    );
    NATIVE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        out,
    ))
}

/// Whether `x` is F32 rows of `cols` the norm runs natively on: a single row unless `rows_any`.
fn norm_takes_rows(x: &TtTensor, cols: usize, rows_any: bool) -> bool {
    norm_takes_rows_of(x, cols, cols, rows_any)
}

/// [`norm_takes_rows`] for a statistic over `width` of the row's `cols` columns at a time (a
/// grouped norm's group): one statistic job takes `width`, not the whole row.
fn norm_takes_rows_of(x: &TtTensor, cols: usize, width: usize, rows_any: bool) -> bool {
    let shape = x.shape().to_vec();
    x.dtype() == DType::F32
        && x.storage_format() == crate::storage::StorageFormat::F32
        && !shape.contains(&0)
        && (rows_any || shape.iter().product::<usize>() == cols)
        && x.is_storable()
        && crate::server::supports_dram(x.device)
        && !matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
        && takes_width(x, cols, width)
}

/// Whether the session has a statistic for rows of `width` columns of `x`, whose rows are `cols`
/// wide. One job's where they fit it. Wider whole rows are read packed where there is one (the same
/// sum, bit for bit), and split where there are more: a sum of another order, so the performance
/// contract's alone (ADR 0008).
pub(crate) fn takes_width(x: &TtTensor, cols: usize, width: usize) -> bool {
    tt_kernels::sfpu::norm::fits(width)
        || (width == cols
            && tt_kernels::sfpu::norm::splits(cols)
            && (x.shape().num_elements() == cols
                || matches!(crate::numerics(x.device), Ok(crate::Numerics::Performance))))
}

/// Burn's composition on this backend: the norm (one op or Burn's five), then `float_mul` by
/// `gamma` reshaped to `[1, .., 1, cols]`, as `RmsNorm::forward` makes it.
fn rms_norm_composed(x: TtTensor, gamma: TtTensor, eps: f32) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    let rank = x.shape().num_dims();
    let normed = float::float_rms_norm(&x, eps).unwrap_or_else(|| {
        let squares = TtBackend::float_mul(x.clone(), x.clone());
        let mean = TtBackend::float_mean_dim(squares, rank - 1);
        let shifted = TtBackend::float_add_scalar(mean, (eps as f64).into());
        let rms = TtBackend::float_sqrt(shifted);
        TtBackend::float_div(x, rms)
    });
    let mut at = vec![1; rank];
    at[rank - 1] = gamma.shape().num_elements();
    let gamma = TtBackend::float_reshape(gamma, at.into());
    TtBackend::float_mul(normed, gamma)
}

/// Burn's `RmsNorm::forward` on a BF16 `x` and `gamma` (roadmap W1, native BF16 arithmetic): the
/// statistic in F32 on `x` widened, cast to BF16; then `x / rms` and `* gamma`, each a BF16 op that
/// rounds once (`float_div`, `float_mul` on BF16 operands) -- the module's three roundings, bit for
/// bit. The statistic is one op (`Session::rms`) where it fits a job, else Burn's four.
fn rms_norm_bf16(x: TtTensor, gamma: TtTensor, eps: f32) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    let rank = x.shape().num_dims();
    let wide = crate::ops::float_compute_input(x.clone());
    let shape = wide.shape().to_vec();
    let cols = shape[rank - 1];
    let one_op = wide.is_storable()
        && crate::server::supports_dram(wide.device)
        && takes_width(&wide, cols, cols)
        && !shape.contains(&0);
    let stat = if one_op {
        let d = plain_dram(&wide);
        let (id, dims) = crate::server::rms_stat(wide.device, d.buffer.id, eps);
        let mut at = shape.clone();
        at[rank - 1] = 1;
        device_result_shaped(wide.device, id, dims, at.into(), DType::F32)
    } else {
        let squares = TtBackend::float_mul(wide.clone(), wide);
        let mean = TtBackend::float_mean_dim(squares, rank - 1);
        let shifted = TtBackend::float_add_scalar(mean, (eps as f64).into());
        TtBackend::float_sqrt(shifted)
    };
    let rms = crate::ops::cast_native(stat, DType::BF16);
    let normed = TtBackend::float_div(x, rms);
    let mut at = vec![1; rank];
    at[rank - 1] = gamma.shape().num_elements();
    let gamma = TtBackend::float_reshape(gamma, at.into());
    TtBackend::float_mul(normed, gamma)
}

/// [`rms_norm_native`], else [`rms_norm_composed`] ([`rms_norm_bf16`] for BF16): charged to an op
/// of its own, `rms_norm`.
pub(crate) fn rms_norm_tt(x: TtTensor, gamma: TtTensor, eps: f32) -> TtTensor {
    let _op = crate::report::enter("rms_norm", true);
    if x.dtype() == DType::BF16 && gamma.dtype() == DType::BF16 {
        let out = rms_norm_bf16(x, gamma, eps);
        crate::report::made(true);
        return out;
    }
    let out = rms_norm_native(&x, &gamma, eps).unwrap_or_else(|| rms_norm_composed(x, gamma, eps));
    crate::report::made(true);
    out
}

/// [`rms_norm_tt`] with its result as `out`: on F32 `x` and `gamma`, the F32 norm rounded once to
/// `out` -- one op where [`rms_norm_native_as`] runs it, else the composition then
/// `cast_native` -- bit for bit `rms_norm_tt(x, gamma).cast(out)` either way. Charged to
/// `rms_norm`.
pub(crate) fn rms_norm_tt_as(x: TtTensor, gamma: TtTensor, eps: f32, out: DType) -> TtTensor {
    if out == x.dtype() {
        return rms_norm_tt(x, gamma, eps);
    }
    let _op = crate::report::enter("rms_norm", true);
    let made = match (x.dtype(), gamma.dtype()) {
        (DType::F32, DType::F32) => rms_norm_native_as(&x, &gamma, eps, out),
        _ => None,
    };
    let made = made.unwrap_or_else(|| {
        let wide = rms_norm_tt(x, gamma, eps);
        crate::ops::cast_native(wide, out)
    });
    crate::report::made(true);
    made
}

/// Whether [`rms_norm`] takes the norm (`TT_RMS_NORM_SCALED=0` declines it, so a model runs its
/// module: the measurement's baseline). Read once.
fn scaled_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_RMS_NORM_SCALED").as_deref() != Ok("0"))
}

/// The custom operation's id on `Tt`: `eps`'s bits ride in it, since a custom operation's IR
/// holds only tensors.
#[cfg(feature = "fusion")]
pub(crate) const FUSED_ID: &str = "tt_rms_norm_scaled";

#[cfg(feature = "fusion")]
pub(crate) mod fused {
    use burn_fusion::stream::{Operation, OperationStreams};
    use burn_fusion::FusionTensor;
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};

    use crate::fusion::TtFusionRuntime;
    use crate::{TtBackend, TtHandle};

    #[derive(Debug)]
    struct RmsNormOp {
        desc: CustomOpIr,
        eps: f32,
    }

    impl Operation<TtFusionRuntime> for RmsNormOp {
        fn execute(&self, handles: &mut HandleContainer<TtHandle>) {
            let ([x, gamma], [out]) = self.desc.as_fixed::<2, 1>();
            let x = handles.get_float_tensor::<TtBackend>(x);
            let gamma = handles.get_float_tensor::<TtBackend>(gamma);
            handles.register_float_tensor::<TtBackend>(
                &out.id,
                super::rms_norm_tt(x, gamma, self.eps),
            );
        }
    }

    /// The scaled norm in `Tt`'s fusion stream as one custom operation, run in order with the
    /// rest.
    pub(crate) fn rms_norm(
        x: FusionTensor<TtFusionRuntime>,
        gamma: FusionTensor<TtFusionRuntime>,
        eps: f32,
    ) -> FusionTensor<TtFusionRuntime> {
        let client = x.client.clone();
        let streams = OperationStreams::with_inputs([&x, &gamma]);
        let out = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), x.dtype);
        let mut desc = CustomOpIr::new(super::FUSED_ID, &[x.into_ir(), gamma.into_ir()], &[out]);
        desc.id = format!("{}:{:08x}", super::FUSED_ID, eps.to_bits());
        client
            .register(
                streams,
                OperationIr::Custom(desc.clone()),
                RmsNormOp { desc, eps },
            )
            .into_iter()
            .next()
            .expect("one output")
    }
}

/// Burn's `RmsNorm` with its scale, `x / sqrt(mean(x x) + eps) * gamma` over the last dimension,
/// as one op on `TtBackend` and `Tt` (a decode row; elsewhere the norm and the product), bit for
/// bit `RmsNorm::forward` there. `None` on any other backend: the caller runs the module. The
/// manual fusion of an op every pre-norm model runs, where burn-fusion's blocks keep a fuser from
/// seeing the scale.
pub fn rms_norm<B: burn_backend::Backend, const D: usize>(
    x: &burn_tensor::Tensor<B, D>,
    gamma: &burn_tensor::Tensor<B, 1>,
    eps: f64,
) -> Option<burn_tensor::Tensor<B, D>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    fn float<X: burn_backend::Backend>(t: TensorPrimitive<X>) -> Option<X::FloatTensorPrimitive> {
        match t {
            TensorPrimitive::Float(t) => Some(t),
            TensorPrimitive::QFloat(_) => None,
        }
    }
    // `RmsNorm::forward` takes a half type's statistic in F32 and casts it back: that composition
    // is the module's own, which a BF16 pair takes as it is (`rms_norm_bf16`).
    let pair = (x.dtype(), gamma.dtype());
    if !matches!(pair, (DType::F32, DType::F32) | (DType::BF16, DType::BF16)) || !scaled_on() {
        return None;
    }
    let eps = eps as f32;
    if TypeId::of::<B>() == TypeId::of::<crate::TtBackend>() {
        let x: Tensor<crate::TtBackend, D> = cast(x.clone())?;
        let g: Tensor<crate::TtBackend, 1> = cast(gamma.clone())?;
        let y = rms_norm_tt(float(x.into_primitive())?, float(g.into_primitive())?, eps);
        return cast(Tensor::<crate::TtBackend, D>::from_primitive(
            TensorPrimitive::Float(y),
        ));
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, D> = cast(x.clone())?;
        let g: Tensor<crate::Tt, 1> = cast(gamma.clone())?;
        let y = fused::rms_norm(float(x.into_primitive())?, float(g.into_primitive())?, eps);
        return cast(Tensor::<crate::Tt, D>::from_primitive(
            TensorPrimitive::Float(y),
        ));
    }
    None
}

/// Grouped norms run as one native call since the process started ([`rms_norm_grouped_count`]).
static GROUPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many grouped RMSNorms have run as one native call in this process ([`rms_norm_grouped`]):
/// what a gate reads to see the op taken. Dev-facing.
#[doc(hidden)]
pub fn rms_norm_grouped_count() -> u64 {
    GROUPED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Whether [`rms_norm_grouped`] takes rows of `cols` columns in groups of `group` (shape only, so
/// a fused stream decides when the op is recorded): groups of whole tiles dividing the row, each
/// one statistic job wide, and more than one of them (one group is [`rms_norm`]).
fn grouped_shape_takes(cols: usize, group: usize) -> bool {
    group > 0
        && group < cols
        && group % 32 == 0
        && cols % group == 0
        && tt_kernels::sfpu::norm::fits(group)
}

/// Why [`grouped_shape_takes`] refuses groups of `group` of a row of `cols` columns.
fn grouped_shape_refusal(cols: usize, group: usize) -> String {
    format!(
        "groups of {group} of a row of {cols} columns: a group must be whole tiles (32 columns), \
         divide the row into two or more, and be at most {} columns",
        tt_kernels::sfpu::norm::MAX_TILES * 32
    )
}

/// [`rms_norm_grouped`] on `TtBackend` as one native call (`Session::rms_norm_grouped_as`), or
/// why the session does not run it: it takes F32 `x` and `gamma` stored plainly on a card with
/// GDDR execution, any number of rows, groups [`grouped_shape_takes`] takes.
fn rms_norm_grouped_native(
    x: &TtTensor,
    gamma: &TtTensor,
    group: usize,
    eps: f32,
) -> Result<TtTensor, String> {
    let shape = x.shape().to_vec();
    let cols = shape.last().copied().unwrap_or(0);
    if !grouped_shape_takes(cols, group) {
        return Err(grouped_shape_refusal(cols, group));
    }
    if gamma.dtype() != DType::F32
        || gamma.storage_format() != crate::storage::StorageFormat::F32
        || gamma.shape().num_elements() != cols
        || x.device != gamma.device
        || !gamma.is_storable()
    {
        return Err(format!(
            "gamma must be {cols} F32 values stored plainly on x's card (it is {:?}, {:?})",
            gamma.dtype(),
            gamma.shape().to_vec()
        ));
    }
    if !norm_takes_rows_of(x, cols, group, true) {
        return Err(format!(
            "x must be F32 rows stored plainly on a card with GDDR execution (it is {:?})",
            x.dtype()
        ));
    }
    let (d, g) = (plain_dram(x), plain_dram(gamma));
    if [g.buffer.rows, g.buffer.cols] != [1, cols] || d.buffer.cols != cols || d.transposed {
        return Err("x or gamma is not stored as rows of the tensor's own width".into());
    }
    let (id, dims) = crate::server::rms_norm_grouped(
        x.device,
        d.buffer.id,
        Some(g.buffer.id),
        group,
        eps,
        false,
    );
    GROUPED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Ok(device_result_shaped(
        x.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        DType::F32,
    ))
}

/// Each grouped norm the native op refused, said once: its shape, group and reason
/// ([`rms_norm_grouped_refusals`]).
static REFUSED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The grouped norms this process composed of Burn ops because the native op refused them, one
/// line a shape, group and reason, as printed on stderr when first met. A gate reads it to see a
/// refusal said; a model can lose much of its time to the composition's copies. Dev-facing.
#[doc(hidden)]
pub fn rms_norm_grouped_refusals() -> Vec<String> {
    REFUSED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Says once that the grouped norm of `shape` in groups of `group` is composed, and why: `here`
/// where burn-tt composes it (with reshape copies), else the caller does.
fn refused(shape: &[usize], group: usize, why: &str, here: bool) {
    let line = format!("rms_norm_grouped of {shape:?} in groups of {group}: {why}");
    let mut said = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&line) {
        let then = if here {
            "burn-tt composes it of Burn ops instead, with reshape copies"
        } else {
            "the caller composes it instead"
        };
        eprintln!("burn-tt: {line}; {then}");
        said.push(line);
    }
}

/// The grouped norm composed from Burn's ops on this backend, with the native op's arithmetic
/// (each group divided by its statistic, then the product by `gamma`): the rows as `[rows,
/// groups, group]`, Burn's five ops of a norm over the last dimension, the rows back, the
/// product by `gamma` reshaped to `[1, .., 1, cols]`.
fn rms_norm_grouped_composed(x: TtTensor, gamma: TtTensor, group: usize, eps: f32) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    let shape = x.shape().to_vec();
    let rank = shape.len();
    let cols = shape[rank - 1];
    let rows = shape.iter().product::<usize>() / cols;
    let grouped = TtBackend::float_reshape(x, [rows, cols / group, group].into());
    let squares = TtBackend::float_mul(grouped.clone(), grouped.clone());
    let mean = TtBackend::float_mean_dim(squares, 2);
    let shifted = TtBackend::float_add_scalar(mean, (eps as f64).into());
    let rms = TtBackend::float_sqrt(shifted);
    let normed = TtBackend::float_div(grouped, rms);
    let normed = TtBackend::float_reshape(normed, shape.into());
    let mut at = vec![1; rank];
    at[rank - 1] = cols;
    let gamma = TtBackend::float_reshape(gamma, at.into());
    TtBackend::float_mul(normed, gamma)
}

/// The grouped norm of `x`'s rows where they are some of a wider buffer's columns
/// ([`rms_norm_heads_native`], a head a group), else `None`.
fn grouped_in_place(x: &TtTensor, gamma: &TtTensor, group: usize, eps: f32) -> Option<TtTensor> {
    use burn_backend::ops::FloatTensorOps;
    let shape = x.shape().to_vec();
    let cols = *shape.last()?;
    let wider = |v: crate::views::Strided| v.src.buffer.cols != cols;
    if !grouped_shape_takes(cols, group) || !x.as_strided().is_some_and(wider) {
        return None;
    }
    let rows = shape.iter().product::<usize>() / cols;
    let heads = burn_backend::Shape::new([1, rows, cols / group, group]);
    let y = rms_norm_heads_native(&TtBackend::float_reshape(x.clone(), heads), gamma, eps)?;
    GROUPED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Some(TtBackend::float_reshape(y, shape.into()))
}

/// [`grouped_in_place`], else [`rms_norm_grouped_native`], else [`rms_norm_grouped_composed`]: charged to an op of its own,
/// `rms_norm_grouped`.
pub(crate) fn rms_norm_grouped_tt(
    x: TtTensor,
    gamma: TtTensor,
    group: usize,
    eps: f32,
) -> TtTensor {
    // Columns of a wider buffer (a joined projection's heads): read where they lie, not copied out.
    if let Some(out) = grouped_in_place(&x, &gamma, group, eps) {
        return out;
    }
    let _op = crate::report::enter("rms_norm_grouped", true);
    let out = rms_norm_grouped_native(&x, &gamma, group, eps).unwrap_or_else(|why| {
        refused(&x.shape().to_vec(), group, &why, true);
        rms_norm_grouped_composed(x, gamma, group, eps)
    });
    crate::report::made(true);
    out
}

/// The grouped norm's custom operation id on `Tt`: `eps`'s bits and the group ride in it.
#[cfg(feature = "fusion")]
pub(crate) const GROUPED_ID: &str = "tt_rms_norm_grouped";

#[cfg(feature = "fusion")]
pub(crate) mod fused_grouped {
    use burn_fusion::stream::{Operation, OperationStreams};
    use burn_fusion::FusionTensor;
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};

    use crate::fusion::TtFusionRuntime;
    use crate::{TtBackend, TtHandle};

    #[derive(Debug)]
    struct GroupedOp {
        desc: CustomOpIr,
        group: usize,
        eps: f32,
    }

    impl Operation<TtFusionRuntime> for GroupedOp {
        fn execute(&self, handles: &mut HandleContainer<TtHandle>) {
            let ([x, gamma], [out]) = self.desc.as_fixed::<2, 1>();
            let x = handles.get_float_tensor::<TtBackend>(x);
            let gamma = handles.get_float_tensor::<TtBackend>(gamma);
            handles.register_float_tensor::<TtBackend>(
                &out.id,
                super::rms_norm_grouped_tt(x, gamma, self.group, self.eps),
            );
        }
    }

    /// The grouped norm in `Tt`'s fusion stream as one custom operation, run in order with the
    /// rest.
    pub(crate) fn rms_norm_grouped(
        x: FusionTensor<TtFusionRuntime>,
        gamma: FusionTensor<TtFusionRuntime>,
        group: usize,
        eps: f32,
    ) -> FusionTensor<TtFusionRuntime> {
        let client = x.client.clone();
        let streams = OperationStreams::with_inputs([&x, &gamma]);
        let out = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), x.dtype);
        let mut desc = CustomOpIr::new(super::GROUPED_ID, &[x.into_ir(), gamma.into_ir()], &[out]);
        desc.id = format!("{}:{group}:{:08x}", super::GROUPED_ID, eps.to_bits());
        client
            .register(
                streams,
                OperationIr::Custom(desc.clone()),
                GroupedOp { desc, group, eps },
            )
            .into_iter()
            .next()
            .expect("one output")
    }
}

/// A grouped RMSNorm with a scale a column, over the last dimension: its `cols` columns in
/// groups of `group`, each group `g` divided by `sqrt(mean(g g) + eps)` of its own columns, then
/// the whole row multiplied by `gamma` (`[cols]`, one scale a column, not a group). For any model
/// with a grouped norm: a group norm over the features, or several streams' norms side by side
/// as one row (Qwen4's hyper-connection streams). One op on `TtBackend` and `Tt`
/// (`Session::rms_norm_grouped_as`): a job a tile row and a group, no barrier between the
/// statistic, the division and the scale; any number of rows. `None` on any other backend, for a
/// type other than F32, and for groups that are not whole tiles (32 columns) dividing the row,
/// wider than a statistic job, or the whole row (that is [`rms_norm`]): the caller composes it.
///
/// Its arithmetic is the division form of the norm, `x / sqrt(mean(x x) + eps) * gamma`, as
/// [`rms_norm`]'s: a composition that multiplies by the statistic's reciprocal instead rounds
/// twice where this rounds once, a difference of a few units in the last place.
pub fn rms_norm_grouped<B: burn_backend::Backend, const D: usize>(
    x: &burn_tensor::Tensor<B, D>,
    gamma: &burn_tensor::Tensor<B, 1>,
    group: usize,
    eps: f64,
) -> Option<burn_tensor::Tensor<B, D>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    fn float<X: burn_backend::Backend>(t: TensorPrimitive<X>) -> Option<X::FloatTensorPrimitive> {
        match t {
            TensorPrimitive::Float(t) => Some(t),
            TensorPrimitive::QFloat(_) => None,
        }
    }
    let cols = *x.dims().last()?;
    let why = if (x.dtype(), gamma.dtype()) != (DType::F32, DType::F32) {
        Some(format!(
            "x and gamma must be F32 (they are {:?} and {:?})",
            x.dtype(),
            gamma.dtype()
        ))
    } else if gamma.dims()[0] != cols {
        Some(format!(
            "gamma has {} values for {cols} columns",
            gamma.dims()[0]
        ))
    } else if !grouped_shape_takes(cols, group) {
        Some(grouped_shape_refusal(cols, group))
    } else {
        None
    };
    if let Some(why) = why {
        // Said on the card's backends only: elsewhere `None` is this function's whole answer.
        #[cfg(feature = "fusion")]
        let card = TypeId::of::<B>() == TypeId::of::<crate::Tt>();
        #[cfg(not(feature = "fusion"))]
        let card = false;
        if card || TypeId::of::<B>() == TypeId::of::<crate::TtBackend>() {
            refused(&x.dims(), group, &why, false);
        }
        return None;
    }
    let eps = eps as f32;
    if TypeId::of::<B>() == TypeId::of::<crate::TtBackend>() {
        let x: Tensor<crate::TtBackend, D> = cast(x.clone())?;
        let g: Tensor<crate::TtBackend, 1> = cast(gamma.clone())?;
        let y = rms_norm_grouped_tt(
            float(x.into_primitive())?,
            float(g.into_primitive())?,
            group,
            eps,
        );
        return cast(Tensor::<crate::TtBackend, D>::from_primitive(
            TensorPrimitive::Float(y),
        ));
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, D> = cast(x.clone())?;
        let g: Tensor<crate::Tt, 1> = cast(gamma.clone())?;
        let y = fused_grouped::rms_norm_grouped(
            float(x.into_primitive())?,
            float(g.into_primitive())?,
            group,
            eps,
        );
        return cast(Tensor::<crate::Tt, D>::from_primitive(
            TensorPrimitive::Float(y),
        ));
    }
    None
}

/// Norms over heads read where they lie since the process started ([`rms_norm_heads_count`]).
static HEADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many [`rms_norm_heads`] calls have read their heads where they lie (no copy of the view
/// made first) in this process: a gate's route probe. Dev-facing.
#[doc(hidden)]
pub fn rms_norm_heads_count() -> u64 {
    HEADS.load(std::sync::atomic::Ordering::SeqCst)
}

/// An RMSNorm over each head of `x` (`[n, t, heads, width]`, F32), each head's `width` values
/// divided by `sqrt(mean(h h) + eps)` of its own, then scaled by `gamma` (`[width]`, every head
/// the same, or `[heads width]`, each head its own columns). The heads are read **where they
/// lie** when `x` is a view whose heads are tile-aligned blocks of one buffer (R1-general step 1,
/// `restores/r1-general-spec.md`): a joined projection's heads (`[t, heads 2d]` sliced to `d`
/// columns a head), or a head-major tensor's heads read token-major (`[heads t, w]` swapped);
/// no copy of the view is made first, and the result's bits are the copy's norm's (the same
/// tiles in the same slots: `Session::rms_norm_grouped_blocks_as`). The result is `[n, t, heads,
/// width]`, a view of a `[n t, heads width]` buffer (token-major, each head its column block).
///
/// `None` (the caller norms as before) on any backend but `TtBackend` and `Tt`, and where the
/// heads are not such blocks: a width not whole tiles or wider than a statistic job, rows not
/// whole tiles, a head not starting on a tile, or `x`'s rows not one run of its buffer's rows.
///
/// On `Tt` the shapes alone decide (`heads_shape_takes`): how `x` lies is known only when its
/// stream runs, and asking would run it. Heads whose shapes qualify are one operation of the
/// stream; where they then turn out not to be blocks, the operation norms them as the caller would
/// have (`rms_norm_heads_tt`), the same bits.
pub fn rms_norm_heads<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 4>,
    gamma: &burn_tensor::Tensor<B, 1>,
    eps: f64,
) -> Option<burn_tensor::Tensor<B, 4>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        if (x.dtype(), gamma.dtype()) != (DType::F32, DType::F32)
            || !heads_shape_takes(x.dims(), gamma.dims()[0])
        {
            return None;
        }
        let x: Tensor<crate::Tt, 4> = cast(x.clone())?;
        let g: Tensor<crate::Tt, 1> = cast(gamma.clone())?;
        let (TensorPrimitive::Float(x), TensorPrimitive::Float(g)) =
            (x.into_primitive(), g.into_primitive())
        else {
            return None;
        };
        let y = fused_heads::rms_norm_heads(x, g, eps as f32);
        return cast(Tensor::<crate::Tt, 4>::from_primitive(
            TensorPrimitive::Float(y),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let x: Tensor<crate::TtBackend, 4> = cast(x.clone())?;
    let g: Tensor<crate::TtBackend, 1> = cast(gamma.clone())?;
    let (TensorPrimitive::Float(x), TensorPrimitive::Float(g)) =
        (x.into_primitive(), g.into_primitive())
    else {
        return None;
    };
    let y = rms_norm_heads_native(&x, &g, eps as f32)?;
    cast(Tensor::<crate::TtBackend, 4>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// Whether heads of shape `[n, t, heads, width]` scaled by `gammas` values may be blocks
/// [`rms_norm_heads`] reads where they lie, as far as shapes say: whole tile rows, whole tile
/// columns a head within one statistic job, and a scale a column of one head or of every head.
#[cfg(feature = "fusion")]
fn heads_shape_takes([n, t, heads, width]: [usize; 4], gammas: usize) -> bool {
    let rows = n * t;
    rows > 0
        && heads > 0
        && rows % 32 == 0
        && width > 0
        && width % 32 == 0
        && tt_kernels::sfpu::norm::fits(width)
        && (gammas == width || gammas == heads * width)
}

/// [`rms_norm_heads_native`], else the norm its callers fall back to on `None`: each head's row by
/// itself with one scale a head ([`rms_norm_tt`]), the rows token-major in groups with a scale a
/// column ([`rms_norm_grouped_tt`]).
#[cfg(feature = "fusion")]
fn rms_norm_heads_tt(x: TtTensor, gamma: TtTensor, eps: f32) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    if let Some(y) = rms_norm_heads_native(&x, &gamma, eps) {
        return y;
    }
    let shape = x.shape();
    let [n, t, heads, width] = [shape[0], shape[1], shape[2], shape[3]];
    if gamma.shape().num_elements() == width {
        return rms_norm_tt(x, gamma, eps);
    }
    let rows = TtBackend::float_reshape(x, [n, t, heads * width].into());
    let y = rms_norm_grouped_tt(rows, gamma, width, eps);
    TtBackend::float_reshape(y, shape)
}

#[cfg(feature = "fusion")]
pub(crate) mod fused_heads {
    use burn_fusion::FusionTensor;

    use crate::fusion::{custom, TtFusionRuntime};
    use crate::TtBackend;

    /// The heads' norm in `Tt`'s fusion stream as one custom operation, run in order with the
    /// rest.
    pub(crate) fn rms_norm_heads(
        x: FusionTensor<TtFusionRuntime>,
        gamma: FusionTensor<TtFusionRuntime>,
        eps: f32,
    ) -> FusionTensor<TtFusionRuntime> {
        let out = (x.shape.clone(), x.dtype);
        custom::register(
            "burn-tt:rms_norm_heads",
            vec![x, gamma],
            &[out],
            std::sync::Arc::new(move |desc, h| {
                let ([x, gamma], [out]) = desc.as_fixed::<2, 1>();
                let x = h.get_float_tensor::<TtBackend>(x);
                let gamma = h.get_float_tensor::<TtBackend>(gamma);
                h.register_float_tensor::<TtBackend>(
                    &out.id,
                    super::rms_norm_heads_tt(x, gamma, eps),
                );
            }),
        )
        .into_iter()
        .next()
        .expect("one output")
    }
}

/// Each head's tile-aligned block of `x`'s buffer, `(the view, rows, the blocks' origins)`, or
/// `None` where `x`'s heads are not such blocks ([`rms_norm_heads`]).
fn head_blocks(x: &TtTensor) -> Option<(crate::views::Strided, usize, Vec<[usize; 2]>)> {
    let shape = x.shape().to_vec();
    let [n, t, heads, width] = <[usize; 4]>::try_from(shape).ok()?;
    let v = x.as_strided()?;
    if v.src.transposed || v.src.buffer.storage != crate::storage::StorageFormat::F32 {
        return None;
    }
    let s = &v.strides;
    // The rows (`n t`) one run of the buffer's rows, each head's columns contiguous.
    let rows_run = s[1] == [1, 0] && (n == 1 || s[0] == [t, 0]);
    if !rows_run || (width > 1 && s[3] != [0, 1]) {
        return None;
    }
    let rows = n * t;
    let (src_rows, src_cols) = (v.src.buffer.rows, v.src.buffer.cols);
    let at: Vec<[usize; 2]> = (0..heads)
        .map(|h| [v.base[0] + h * s[2][0], v.base[1] + h * s[2][1]])
        .collect();
    let fits = |&[r0, c0]: &[usize; 2]| {
        r0 % 32 == 0 && c0 % 32 == 0 && r0 + rows <= src_rows && c0 + width <= src_cols
    };
    if rows % 32 != 0 || width % 32 != 0 || !at.iter().all(fits) {
        return None;
    }
    Some((v, rows, at))
}

fn rms_norm_heads_native(x: &TtTensor, gamma: &TtTensor, eps: f32) -> Option<TtTensor> {
    let shape = x.shape().to_vec();
    if x.dtype() != DType::F32 || !crate::server::supports_dram(x.device) || shape.len() != 4 {
        return None;
    }
    let [n, t, heads, width] = [shape[0], shape[1], shape[2], shape[3]];
    if !tt_kernels::sfpu::norm::fits(width) {
        return None;
    }
    let gn = gamma.shape().num_elements();
    if gamma.dtype() != DType::F32
        || gamma.storage_format() != crate::storage::StorageFormat::F32
        || (gn != width && gn != heads * width)
        || gamma.device != x.device
        || !gamma.is_storable()
    {
        return None;
    }
    let (v, rows, at) = head_blocks(x)?;
    v.src.current();
    let g = plain_dram(&reshaped(gamma.clone(), burn_backend::Shape::new([1, gn])));
    if g.transposed || [g.buffer.rows, g.buffer.cols] != [1, gn] {
        return None;
    }
    let _op = crate::report::enter("rms_norm_heads", true);
    let (id, dims) = crate::server::rms_norm_blocks(
        x.device,
        v.src.buffer.id,
        rows,
        width,
        at,
        Some(g.buffer.id),
        eps,
    );
    HEADS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    crate::report::made(true);
    let plain = device_result_shaped(
        x.device,
        id,
        dims,
        burn_backend::Shape::new([rows, heads * width]),
        DType::F32,
    );
    let d = plain.to_dram().clone();
    Some(TtTensor::view(
        crate::views::Strided {
            src: d,
            base: [0, 0],
            strides: vec![[t, 0], [1, 0], [0, width], [0, 1]],
        },
        burn_backend::Shape::new([n, t, heads, width]),
        DType::F32,
        x.device,
    ))
}
