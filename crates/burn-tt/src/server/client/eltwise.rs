//! Element-wise ops, over whole buffers and over blocks.

use crate::server::ids::dims_of;
use crate::server::note;
use crate::server::queue::submit;
use crate::server::{BlockArg, BufferName, Float, PowArg, Rounding};
use crate::TtDevice;

/// Element-wise on the device -- the whole op, both scalars, and a ternary
/// op's third operand -- without waiting: the result is `a`'s shape.
pub(crate) fn eltwise_op(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferName,
    b: Option<BufferName>,
    c: Option<BufferName>,
) -> (BufferName, [usize; 2]) {
    eltwise_op_as(device, op, a, b, c, Rounding::None)
}

/// [`eltwise_op`], its F32 result rounded once to BF16 on the card as `round` says
/// (`RoundedOps::eltwise_op_as`), without waiting.
pub(crate) fn eltwise_op_as(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferName,
    b: Option<BufferName>,
    c: Option<BufferName>,
    round: Rounding,
) -> (BufferName, [usize; 2]) {
    let slot = note::slot(&op, b.is_none() && c.is_none());
    let dims = dims_of(a);
    submit(
        "eltwise",
        device,
        dims,
        move || match round {
            Rounding::None => format!("element-wise {:#x}", op.kind),
            Rounding::Bf16 => format!("element-wise {:#x}, a BF16 result", op.kind),
        },
        move |engine, ids| {
            if let Some((numbers, i)) = slot {
                let a = BlockArg {
                    id: ids.get(a)?,
                    at: [0, 0],
                    dims,
                };
                return engine.eltwise_with_number(op.kind, a, (ids.get(numbers)?, i), round);
            }
            let b = ids.optional(b)?;
            let c = ids.optional(c)?;
            match round {
                Rounding::None => engine.eltwise_op(op, ids.get(a)?, b, c),
                Rounding::Bf16 => engine.eltwise_op_as(op, ids.get(a)?, b, c, round),
            }
        },
    )
}

/// [`eltwise_op_as`] of an element-wise chain (`tt_kernels::sfpu::chain`), without waiting:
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

/// [`eltwise_op`] over blocks of resident buffers, without waiting: the
/// result is `a`'s block's dims, its F32 result rounded once to BF16 on the card as `round` says
/// (`RoundedOps::eltwise_blocks_as`).
pub(crate) fn eltwise_blocks_as(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BlockArg<BufferName>,
    b: Option<BlockArg<BufferName>>,
    c: Option<BlockArg<BufferName>>,
    round: Rounding,
) -> (BufferName, [usize; 2]) {
    let slot = note::slot(&op, b.is_none() && c.is_none());
    submit(
        "eltwise",
        device,
        a.dims,
        move || match round {
            Rounding::None => format!("element-wise {:#x} on blocks", op.kind),
            Rounding::Bf16 => format!("element-wise {:#x} on blocks, a BF16 result", op.kind),
        },
        move |engine, ids| {
            if let Some((numbers, i)) = slot {
                return engine.eltwise_with_number(
                    op.kind,
                    ids.block(a)?,
                    (ids.get(numbers)?, i),
                    round,
                );
            }
            let block = |of: Option<_>| of.map(|of| ids.block(of)).transpose();
            let (b, c) = (block(b)?, block(c)?);
            match round {
                Rounding::None => engine.eltwise_blocks(op, ids.block(a)?, b, c),
                Rounding::Bf16 => engine.eltwise_blocks_as(op, ids.block(a)?, b, c, round),
            }
        },
    )
}

/// Rotary position embedding as one op on the device, without waiting: `x`'s block's dims.
pub(crate) fn rope_blocks(
    device: TtDevice,
    x: BlockArg<BufferName>,
    cos: BlockArg<BufferName>,
    sin: BlockArg<BufferName>,
    head: usize,
    out: Float,
) -> (BufferName, [usize; 2]) {
    submit(
        "rope",
        device,
        x.dims,
        move || format!("rope, heads of {head}"),
        move |engine, ids| {
            engine.rope_blocks(ids.block(x)?, ids.block(cos)?, ids.block(sin)?, head, out)
        },
    )
}

/// `x^y` on the device, without waiting: `x`'s shape.
pub(crate) fn pow(
    device: TtDevice,
    x: BufferName,
    y: PowArg<BufferName>,
) -> (BufferName, [usize; 2]) {
    submit(
        "pow",
        device,
        dims_of(x),
        || "pow".into(),
        move |engine, ids| {
            let y = match y {
                PowArg::Tensor(t) => PowArg::Tensor(ids.get(t)?),
                PowArg::Int(t) => PowArg::Int(ids.get(t)?),
                PowArg::Scalar(s) => PowArg::Scalar(s),
            };
            engine.pow(ids.get(x)?, y)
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
