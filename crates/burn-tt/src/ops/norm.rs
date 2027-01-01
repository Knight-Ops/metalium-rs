//! RMSNorm with its scale as one op (`Session::rms_norm` with `gamma`), for a model to call where
//! burn-fusion's blocks keep a fuser from seeing the scale: Burn's `RmsNorm::forward` multiplies
//! by `gamma.unsqueeze()`, a `Reshape` of a tensor the norm's chain never read, which burn-fusion
//! puts in a block of its own, so on `Tt` the product by `gamma` was an op after the norm. One op
//! on a decode row here, bit for bit the composition `(x / sqrt(mean(x x) + eps)) * gamma`.

use crate::server::Float;
use burn_backend::DType;
use burn_tensor::Tensor;
use tt_kernels::sfpu::norm::Statistic;

use super::card_op::{card_op_always, card_op_or, float as operand, on_card};
use super::*;
use crate::config::BurnTtConfig;
use crate::server::NormBlocks;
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
        Float::of(out),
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
        let shifted = TtBackend::float_add_scalar(mean, f64::from(eps).into());
        let rms = TtBackend::float_sqrt(shifted);
        TtBackend::float_div(x, rms)
    });
    let mut at = vec![1; rank];
    at[rank - 1] = gamma.shape().num_elements();
    let gamma = TtBackend::float_reshape(gamma, at.into());
    TtBackend::float_mul(normed, gamma)
}

/// Burn's `RmsNorm::forward` on a BF16 `x` and `gamma` : the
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
        let mut at = shape;
        at[rank - 1] = 1;
        device_result_shaped(wide.device, id, dims, at.into(), DType::F32)
    } else {
        let squares = TtBackend::float_mul(wide.clone(), wide);
        let mean = TtBackend::float_mean_dim(squares, rank - 1);
        let shifted = TtBackend::float_add_scalar(mean, f64::from(eps).into());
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

/// Burn's `RmsNorm` with its scale, `x / sqrt(mean(x x) + eps) * gamma` over the last dimension,
/// as one op on `TtBackend` and `Tt` (a decode row; elsewhere the norm and the product), bit for
/// bit `RmsNorm::forward` there. `None` on any other backend, or with `TT_RMS_NORM_SCALED=0`: the caller runs the module. The
/// manual fusion of an op every pre-norm model runs, where burn-fusion's blocks keep a fuser from
/// seeing the scale.
pub fn rms_norm<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    gamma: &Tensor<B, 1>,
    eps: f64,
) -> Option<Tensor<B, D>> {
    // `RmsNorm::forward` takes a half type's statistic in F32 and casts it back: that composition
    // is the module's own, which a BF16 pair takes as it is (`rms_norm_bf16`).
    let pair = (x.dtype(), gamma.dtype());
    if !matches!(pair, (DType::F32, DType::F32) | (DType::BF16, DType::BF16))
        || !BurnTtConfig::get().rms_norm_scaled
    {
        return None;
    }
    let eps = eps as f32;
    if !on_card::<B>() {
        return super::rounded::tracked_norm(x, gamma, eps);
    }
    let made = card_op_always(
        format_args!("tt_rms_norm_scaled:{:08x}", eps.to_bits()),
        [operand(x.clone())?, operand(gamma.clone())?],
        [(&x.dims(), x.dtype())],
        move |[x, gamma]| [rms_norm_tt(x, gamma, eps)],
    );
    made.map(|[y]| y.float())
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

/// [`rms_norm_grouped`] on `TtBackend` as one native call (`Session::normalize_grouped_as`), or
/// why the session does not run it: it takes F32 `x` and `gamma` stored plainly on a card with
/// GDDR execution, any number of rows, groups [`grouped_shape_takes`] takes.
fn rms_norm_grouped_native(
    x: &TtTensor,
    gamma: &TtTensor,
    group: usize,
    stat: Statistic,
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
    let (id, dims) =
        crate::server::rms_norm_grouped(x.device, d.buffer.id, Some(g.buffer.id), group, stat);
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
    REFUSED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Says once that the grouped norm of `shape` in groups of `group` is composed, and why: `here`
/// where burn-tt composes it (with reshape copies), else the caller does.
fn refused(shape: &[usize], group: usize, why: &str, here: bool) {
    let line = format!("rms_norm_grouped of {shape:?} in groups of {group}: {why}");
    let mut said = REFUSED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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
/// (each group by its statistic, then the product by `gamma`): the rows as `[rows,
/// groups, group]`, Burn's five ops of a norm over the last dimension, the rows back, the
/// product by `gamma` reshaped to `[1, .., 1, cols]`.
fn rms_norm_grouped_composed(
    x: TtTensor,
    gamma: TtTensor,
    group: usize,
    form: Form,
    eps: f32,
) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    let shape = x.shape().to_vec();
    let rank = shape.len();
    let cols = shape[rank - 1];
    let rows = shape.iter().product::<usize>() / cols;
    let grouped = TtBackend::float_reshape(x, [rows, cols / group, group].into());
    let squares = TtBackend::float_mul(grouped.clone(), grouped.clone());
    let mean = TtBackend::float_mean_dim(squares, 2);
    let shifted = TtBackend::float_add_scalar(mean, f64::from(eps).into());
    let rms = TtBackend::float_sqrt(shifted);
    let normed = match form {
        Form::Divided => TtBackend::float_div(grouped, rms),
        Form::ByReciprocal => TtBackend::float_mul(grouped, TtBackend::float_recip(rms)),
    };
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

/// How a grouped norm applies each group's `rms = sqrt(mean(g g) + eps)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// `g / rms`, rounded once.
    Divided,
    /// `g (1 / rms)`, rounded twice: the bits of a model that composes it so.
    ByReciprocal,
}

impl Form {
    fn statistic(self, eps: f32) -> Statistic {
        match self {
            Form::Divided => Statistic::Rms { eps },
            Form::ByReciprocal => Statistic::InverseRms { eps },
        }
    }
}

/// [`grouped_in_place`] (the division alone), else [`rms_norm_grouped_native`], else
/// [`rms_norm_grouped_composed`]: charged to an op of its own, `rms_norm_grouped`.
pub(crate) fn rms_norm_grouped_tt(
    x: TtTensor,
    gamma: TtTensor,
    group: usize,
    form: Form,
    eps: f32,
) -> TtTensor {
    // Columns of a wider buffer (a joined projection's heads): read where they lie, not copied out.
    if form == Form::Divided {
        if let Some(out) = grouped_in_place(&x, &gamma, group, eps) {
            return out;
        }
    }
    let _op = crate::report::enter("rms_norm_grouped", true);
    let out = rms_norm_grouped_native(&x, &gamma, group, form.statistic(eps));
    let out = out.unwrap_or_else(|why| {
        refused(&x.shape().to_vec(), group, &why, true);
        rms_norm_grouped_composed(x, gamma, group, form, eps)
    });
    crate::report::made(true);
    out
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
/// twice where this rounds once, a difference of a few units in the last place
/// ([`rms_norm_grouped_by_reciprocal`]).
pub fn rms_norm_grouped<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    gamma: &Tensor<B, 1>,
    group: usize,
    eps: f64,
) -> Option<Tensor<B, D>> {
    grouped_as(x, gamma, group, Form::Divided, eps)
}

/// [`rms_norm_grouped`] as a composition with a reciprocal computes it, `x sqrt(mean(x x) +
/// eps).recip() * gamma`, bit for bit what those ops give on the card.
pub fn rms_norm_grouped_by_reciprocal<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    gamma: &Tensor<B, 1>,
    group: usize,
    eps: f64,
) -> Option<Tensor<B, D>> {
    grouped_as(x, gamma, group, Form::ByReciprocal, eps)
}

fn grouped_as<B: burn_backend::Backend, const D: usize>(
    x: &Tensor<B, D>,
    gamma: &Tensor<B, 1>,
    group: usize,
    form: Form,
    eps: f64,
) -> Option<Tensor<B, D>> {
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
        if on_card::<B>() {
            refused(&x.dims(), group, &why, false);
        }
        return None;
    }
    let eps = eps as f32;
    let made = card_op_always(
        format_args!("tt_rms_norm_grouped:{group}:{form:?}:{:08x}", eps.to_bits()),
        [operand(x.clone())?, operand(gamma.clone())?],
        [(&x.dims(), DType::F32)],
        move |[x, gamma]| [rms_norm_grouped_tt(x, gamma, group, form, eps)],
    );
    made.map(|[y]| y.float())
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
/// lie** when `x` is a view whose heads are tile-aligned blocks of one buffer: a joined projection's heads (`[t, heads 2d]` sliced to `d`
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
/// have (`rms_norm_heads_composed`), the same bits.
pub fn rms_norm_heads<B: burn_backend::Backend>(
    x: &Tensor<B, 4>,
    gamma: &Tensor<B, 1>,
    eps: f64,
) -> Option<Tensor<B, 4>> {
    let dims = x.dims();
    if (x.dtype(), gamma.dtype()) != (DType::F32, DType::F32)
        || !heads_shape_takes(dims, gamma.dims()[0])
    {
        return None;
    }
    let eps = eps as f32;
    let made = card_op_or(
        "burn-tt:rms_norm_heads",
        [operand(x.clone())?, operand(gamma.clone())?],
        [(&dims, DType::F32)],
        move |[x, gamma]| rms_norm_heads_native(x, gamma, eps).map(|y| [y]),
        move |[x, gamma]| [rms_norm_heads_composed(x, gamma, eps)],
    );
    made.map(|[y]| y.float())
}

/// Whether heads of shape `[n, t, heads, width]` scaled by `gammas` values may be blocks
/// [`rms_norm_heads`] reads where they lie, as far as shapes say: whole tile rows, whole tile
/// columns a head within one statistic job, and a scale a column of one head or of every head.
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

/// The norm a caller of [`rms_norm_heads`] falls back to on `None`: each head's row by itself with
/// one scale a head ([`rms_norm_tt`]), the rows token-major in groups with a scale a column
/// ([`rms_norm_grouped_tt`]).
fn rms_norm_heads_composed(x: TtTensor, gamma: TtTensor, eps: f32) -> TtTensor {
    use burn_backend::ops::FloatTensorOps;
    let shape = x.shape();
    let [n, t, heads, width] = [shape[0], shape[1], shape[2], shape[3]];
    if gamma.shape().num_elements() == width {
        return rms_norm_tt(x, gamma, eps);
    }
    let rows = TtBackend::float_reshape(x, [n, t, heads * width].into());
    let y = rms_norm_grouped_tt(rows, gamma, width, Form::Divided, eps);
    TtBackend::float_reshape(y, shape)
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
        NormBlocks { rows, width, at },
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
