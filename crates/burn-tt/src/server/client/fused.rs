//! The ops that only the fusers queue.

use crate::server::ids::dims_of;
use crate::server::queue::submit;
use crate::server::BufferName;
use crate::TtDevice;

/// [`super::eltwise_op_as`] of an element-wise chain (`tt_kernels::sfpu::chain`), without waiting:
/// the result is `dims`, `a`'s matrix or its one row where the chain sums rows
/// (`Chain::reduces`).
pub(crate) fn chain_op(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferName,
    b: Option<BufferName>,
    c: Option<BufferName>,
    dims: [usize; 2],
) -> (BufferName, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims,
        move || format!("element-wise chain {:#x}", op.kind),
        move |engine, ids| {
            let b = ids.optional(b)?;
            let c = ids.optional(c)?;
            engine.eltwise_op(op, ids.get(a)?, b, c)
        },
    )
}

/// [`chain_op`] where `b` or `c` is a column-block operand of `spread`'s tiles a block
/// (`Session::eltwise3_spread`), without waiting: the result is `dims`, `a`'s matrix.
pub(crate) fn eltwise_spread(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferName,
    b: Option<BufferName>,
    c: Option<BufferName>,
    spread: [usize; 2],
    dims: [usize; 2],
) -> (BufferName, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims,
        move || format!("element-wise {:#x} over column blocks", op.kind),
        move |engine, ids| {
            let b = ids.optional(b)?;
            let c = ids.optional(c)?;
            engine.eltwise_spread(op, ids.get(a)?, b, c, spread)
        },
    )
}

/// A router's weights from its picks, `ids`' dims, F32 (`TopKOps::pick_normalize`), without
/// waiting.
pub(crate) fn pick_normalize(
    device: TtDevice,
    x: BufferName,
    picks: BufferName,
    eps: Option<f32>,
    scale: Option<f32>,
) -> (BufferName, [usize; 2]) {
    submit(
        "pick_normalize",
        device,
        dims_of(picks),
        || "a router's picks normalised".to_string(),
        move |engine, ids| engine.pick_normalize(ids.get(x)?, ids.get(picks)?, eps, scale),
    )
}

/// An L2 clip of each row, `a`'s dims, F32 (`ReduceOps::l2_clip`), without waiting.
pub(crate) fn l2_clip(
    device: TtDevice,
    a: BufferName,
    eps: f32,
    scale: f32,
    cap: f32,
) -> (BufferName, [usize; 2]) {
    submit(
        "l2_clip",
        device,
        dims_of(a),
        move || format!("eps {eps:e}, scale {scale:e}, cap {cap:e}"),
        move |engine, ids| engine.l2_clip(ids.get(a)?, eps, scale, cap),
    )
}

/// `a` (`[rows, k]`, 32-bit) laid out as a column-block operand on the card
/// (`Session::spread_cols`): a new buffer of `dims` (`[ceil(rows / 32) k 32, 32]`), named
/// before the job runs.
pub(crate) fn spread_cols(
    device: TtDevice,
    a: BufferName,
    dims: [usize; 2],
) -> (BufferName, [usize; 2]) {
    submit(
        "spread_cols",
        device,
        dims,
        || "a column spread".into(),
        move |engine, ids| engine.spread_cols(ids.get(a)?),
    )
}
