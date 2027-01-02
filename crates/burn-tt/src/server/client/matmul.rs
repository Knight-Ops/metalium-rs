//! Matrix products.

use crate::server::ids::dims_of;
#[cfg(doc)]
use crate::server::query::supports_batched_layout;
use crate::server::queue::{submit, timed_run};
use crate::server::{BufferName, Float, MatmulArg};
use crate::TtDevice;
use tt_kernels::session::BatchedLayout;
use tt_kernels::tensor::{Bf16Rounding, Block, Elem, ResultAs, SumOrder};

/// `A[m, k] @ B[k, n]` on `device`, panicking on a device error.
pub(crate) fn matmul(device: TtDevice, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Vec<f32> {
    crate::report::staged(mkn);
    let (a, b) = (a.to_vec(), b.to_vec());
    timed_run("matmul_host", device, move |engine, _| {
        engine.matmul(&a, &b, mkn)
    })
    .unwrap_or_else(|e| panic!("matmul {mkn:?} on {device}: {e}"))
}

/// The `[m, n]` of `a @ b`.
fn product_dims(a: MatmulArg<BufferName>, b: MatmulArg<BufferName>) -> [usize; 2] {
    let (at, bt) = (usize::from(a.transposed), usize::from(b.transposed));
    [dims_of(a.id)[at], dims_of(b.id)[1 - bt]]
}

/// In which order a product built now may be added: in any, in a training step under the performance contract
/// (ADR 0008). An inference trace adds in order under either.
fn sum_order(device: TtDevice) -> SumOrder {
    match crate::trace::capturing_training(device) && crate::numerics::reorders(device) {
        true => SumOrder::Any,
        false => SumOrder::Ascending,
    }
}

/// `op(A) @ op(B)` on the device, without waiting.
pub(crate) fn matmul_dram(
    device: TtDevice,
    a: MatmulArg<BufferName>,
    b: MatmulArg<BufferName>,
) -> (BufferName, [usize; 2]) {
    submit(
        "matmul_dram",
        device,
        product_dims(a, b),
        move || "matmul".into(),
        {
            // Frozen at submit time, as the matmul mode is: the closure runs on the server thread.
            let fidelity = crate::matmul_mode::fidelity_override();
            let sums = sum_order(device);
            move |engine, ids| match fidelity {
                None if sums == SumOrder::Any => {
                    let out = ResultAs {
                        sums,
                        ..Elem::F32.into()
                    };
                    engine.matmul_dram_as(ids.operand(a)?, ids.operand(b)?, out)
                }
                None => engine.matmul_dram(ids.operand(a)?, ids.operand(b)?),
                Some(f) => engine.matmul_dram_at(ids.operand(a)?, ids.operand(b)?, f),
            }
        },
    )
}

/// [`matmul_dram`] with a BF16 result or a BFP8 one (`MatmulOps::matmul_dram_as`), without
/// waiting. A BF16 one is rounded with ties to even under the reference contract, and by the packer,
/// ties away from zero, under the performance contract. At a fidelity override, the product at it
/// narrowed once, ties to even.
pub(crate) fn matmul_dram_as(
    device: TtDevice,
    a: MatmulArg<BufferName>,
    b: MatmulArg<BufferName>,
    out: Elem,
) -> (BufferName, [usize; 2]) {
    submit(
        "matmul_dram",
        device,
        product_dims(a, b),
        move || format!("matmul, a {out:?} result"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            let rounding = match crate::numerics::reorders(device) {
                true => Bf16Rounding::TiesAway,
                false => Bf16Rounding::TiesEven,
            };
            let sums = sum_order(device);
            move |engine, ids| {
                let (a, b) = (ids.operand(a)?, ids.operand(b)?);
                match fidelity {
                    None => engine.matmul_dram_as(
                        a,
                        b,
                        ResultAs {
                            elem: out,
                            rounding,
                            sums,
                        },
                    ),
                    Some(f) => {
                        let (c, _) = engine.matmul_dram_at(a, b, f)?;
                        let out = match out {
                            Elem::BFP8 => {
                                engine.cast_bfp(c, Some(tt_kernels::bfp::BfpFormat::Bfp8))
                            }
                            _ => engine.cast_float(c, Float::Bf16),
                        };
                        engine.free(c);
                        out
                    }
                }
            }
        },
    )
}

/// A batched matmul over blocks on the device with `layout`
/// (`Session::matmul_dram_batched_with`), without waiting. Only where
/// [`supports_batched_layout`], at the attachment's own fidelity.
pub(crate) fn matmul_dram_batched_layout(
    device: TtDevice,
    a: BufferName,
    b: BufferName,
    items: Vec<(Block, Block)>,
    mkn: [usize; 3],
    layout: BatchedLayout,
) -> (BufferName, [usize; 2]) {
    let [m, _, n] = mkn;
    let rows = if layout.stacked || items.len() == 1 {
        items.len() * m
    } else {
        items.len() * m.div_ceil(32) * 32
    };
    submit(
        "matmul_dram",
        device,
        [rows, n],
        || "batched matmul".into(),
        move |engine, ids| {
            engine.matmul_dram_batched_layout(ids.get(a)?, ids.get(b)?, &items, mkn, layout)
        },
    )
}

/// A batched matmul over blocks on the device, without waiting.
pub(crate) fn matmul_dram_batched(
    device: TtDevice,
    a: BufferName,
    b: BufferName,
    items: Vec<(Block, Block)>,
    mkn: [usize; 3],
) -> (BufferName, [usize; 2]) {
    let [m, _, n] = mkn;
    submit(
        "matmul_dram",
        device,
        [items.len() * m, n],
        || "batched matmul".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, ids| match fidelity {
                None => engine.matmul_dram_batched(ids.get(a)?, ids.get(b)?, &items, mkn),
                Some(f) => engine.matmul_dram_batched_at(ids.get(a)?, ids.get(b)?, &items, mkn, f),
            }
        },
    )
}
