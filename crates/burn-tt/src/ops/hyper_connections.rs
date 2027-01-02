//! Hyper-connection reads and writes as fused ops.

use burn_tensor::activation::silu;
use tt_isa::format::TileFormat;
use tt_kernels::hyper_fused::BoundaryShape;

use super::card_op::{
    burn_float, callers_numerics, card_op, card_op_or, device_float, float, on_card, tt_device,
    under, Operand,
};
use super::*;
use crate::server::HyperBoundary;
use crate::storage::StorageFormat;

/// Fused L1-resident hyper-connection write + grouped RMSNorm (`Session::hyper_write_norm`):
/// computes `x_next = x + w_s * y` and `xn = rms_norm_grouped(x_next, scale, H, eps)` keeping
/// `x_next` wholly in L1 between the two phases. Returns `None` on non-`burn-tt` backends or
/// shapes that do not fit the L1 arena.
pub fn hyper_write_norm<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 3>,
    y: &burn_tensor::Tensor<B, 3>,
    w: &burn_tensor::Tensor<B, 3>,
    scale: &burn_tensor::Tensor<B, 1>,
    streams: usize,
    eps: f64,
) -> Option<(burn_tensor::Tensor<B, 3>, burn_tensor::Tensor<B, 3>)> {
    let ([n, t, width], [yn, yt, h], [wn, wt, ws], [sc]) =
        (x.dims(), y.dims(), w.dims(), scale.dims());
    let rows = n * t;
    let fits = rows > 0
        && streams > 0
        && streams <= 32
        && width > 0
        && width % streams == 0
        && h == width / streams
        && h % 32 == 0
        && yn == n
        && yt == t
        && wn == n
        && wt == t
        && ws == streams
        && sc == width
        && x.dtype() == DType::F32
        && y.dtype() == DType::F32
        && w.dtype() == DType::F32
        && scale.dtype() == DType::F32
        && tt_kernels::hyper_fused::write_norm_fits(h, streams);
    if !fits {
        return None;
    }
    let eps = eps as f32;
    let shape = [n, t, width];
    let made = card_op(
        "burn-tt:hyper_write_norm",
        [
            float(x.clone())?,
            float(y.clone())?,
            float(w.clone())?,
            float(scale.clone())?,
        ],
        [(&shape, DType::F32); 2],
        move |[x, y, w, scale]| {
            let x = TtBackend::float_reshape(x.clone(), [rows, width].into());
            let y = TtBackend::float_reshape(y.clone(), [rows, h].into());
            let w = TtBackend::float_reshape(w.clone(), [rows, streams].into());
            let scale = TtBackend::float_reshape(scale.clone(), [1, width].into());
            let device = x.device;
            if !crate::server::supports_dram(device) {
                return None;
            }
            let _op = crate::report::enter("hyper_write_norm", true);
            let operands = [&x, &y, &w, &scale].map(plain_dram);
            let ids = operands.each_ref().map(|d| d.buffer.id);
            let made = crate::server::hyper_write_norm(device, ids, streams, eps);
            crate::report::made(true);
            let made: [_; 2] = made.try_into().expect("the stream and its norm");
            Some(made.map(|(id, dims)| {
                TtBackend::float_reshape(device_result(device, id, dims), shape.into())
            }))
        },
    );
    made.map(|[x_next, xn]| (x_next.float(), xn.float()))
}

/// Fused L1-resident hyper-connection read mix (`Session::hyper_read_mix`): computes
/// `mean_s(sigmoid(m_low @ w_up_s) * xn_s)` keeping `W_up` for all streams, `m_low`, `logits`,
/// and the running sum wholly in L1. Returns `None` on non-`burn-tt` backends or shapes that do
/// not fit the L1 arena.
pub fn hyper_read_mix<B: burn_backend::Backend>(
    m_low: &burn_tensor::Tensor<B, 3>,
    w_up: &burn_tensor::Tensor<B, 2>,
    xn: &burn_tensor::Tensor<B, 3>,
    streams: usize,
) -> Option<burn_tensor::Tensor<B, 3>> {
    let ([n, t, r], [wr, wc], [xn_n, xn_t, width]) = (m_low.dims(), w_up.dims(), xn.dims());
    let rows = n * t;
    let h = width.checked_div(streams)?;
    let fits = rows > 0
        && streams > 0
        && width > 0
        && width % streams == 0
        && h % 32 == 0
        && r > 0
        && r % 32 == 0
        && xn_n == n
        && xn_t == t
        && wr == r
        && wc == width
        && m_low.dtype() == DType::F32
        && xn.dtype() == DType::F32
        && tt_kernels::hyper_fused::read_mix_fits(h, r, streams, tt_isa::format::TileFormat::FP32);
    if !fits {
        return None;
    }
    let made = card_op(
        "burn-tt:hyper_read_mix",
        [
            float(m_low.clone())?,
            float(w_up.clone())?,
            float(xn.clone())?,
        ],
        [(&[n, t, h], DType::F32)],
        move |[m_low, w_up, xn]| {
            let m_low = TtBackend::float_reshape(m_low.clone(), [rows, r].into());
            let xn = TtBackend::float_reshape(xn.clone(), [rows, width].into());
            let device = m_low.device;
            if !crate::server::supports_dram(device) {
                return None;
            }
            let _op = crate::report::enter("hyper_read_mix", true);
            let (dm, dw, dx) = (plain_dram(&m_low), w_up.to_dram(), plain_dram(&xn));
            if dw.transposed {
                return None;
            }
            let (id, made) = crate::server::hyper_read_mix(
                device,
                dm.buffer.id,
                dw.buffer.id,
                dx.buffer.id,
                streams,
            );
            crate::report::made(true);
            let y = device_result(device, id, made);
            Some([TtBackend::float_reshape(y, [n, t, h].into())])
        },
    );
    made.map(|[y]| y.float())
}

/// What a hyper-connection reads the streams with.
#[derive(Clone, Copy)]
pub struct HyperRead<'a, B: burn_backend::Backend> {
    /// The grouped norm's scale, `[S H]`, and its epsilon.
    pub scale: &'a burn_tensor::Tensor<B, 1>,
    pub eps: f64,
    /// `[S H, R]`, `[R, S H]` and `[S H, S]`.
    pub down: &'a burn_tensor::Tensor<B, 2>,
    pub up: &'a burn_tensor::Tensor<B, 2>,
    pub inject: &'a burn_tensor::Tensor<B, 2>,
}

/// A hyper-connection's boundary of a few rows as one op (`Session::hyper_boundary`): a block's output
/// `y` (`[n, t, H]`) written to the streams `x` (`[n, t, S H]`) by its weights `w` (`[n, t, S]`), and the
/// next block's input read from them. `[x_next, mixed, w_next]`:
///
/// - `x_next = x + w_s y`, and `xn` its RMSNorm a stream;
/// - `mixed = mean_s(sigmoid(silu(xn @ down / S) @ up) xn)`;
/// - `w_next = 2 sigmoid(xn @ inject / S)`.
///
/// It adds its sums up in another order than the ops it stands for, so it is the performance contract's
/// only (ADR 0008). `None` under the reference contract, on another backend, and for shapes or a card it
/// is not for: the caller composes. On `Tt` the stream's op composes them itself where the weights are
/// not stored as the op reads them.
pub fn hyper_boundary<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 3>,
    y: &burn_tensor::Tensor<B, 3>,
    w: &burn_tensor::Tensor<B, 3>,
    read: HyperRead<'_, B>,
) -> Option<[burn_tensor::Tensor<B, 3>; 3]> {
    let ([n, t, hidden], [.., streams]) = (y.dims(), w.dims());
    let HyperRead {
        scale,
        eps,
        down,
        up,
        inject,
    } = read;
    let (width, low) = (streams * hidden, down.dims()[1]);
    let shape = BoundaryShape {
        rows: n * t,
        streams,
        hidden,
        low,
    };
    let sound = x.dims() == [n, t, width]
        && w.dims() == [n, t, streams]
        && scale.dims() == [width]
        && down.dims() == [width, low]
        && up.dims() == [low, width]
        && inject.dims() == [width, streams]
        && [x.dtype(), y.dtype(), w.dtype(), scale.dtype()] == [DType::F32; 4];
    let units = shape.units().filter(|_| sound && on_card::<B>())?;
    let device = tt_device::<B>(&x.device())?;
    // The one-card oracle of two cards (`set_row_parallel_halves`) runs the ops they run.
    let own_order = crate::tp::row_parallel_halves().is_ok_and(|halves| !halves);
    if !own_order
        || !crate::numerics::reorders(device)
        || !crate::server::supports_dram(device)
        || crate::server::linked_units(device) < units
    {
        return None;
    }
    let numerics = callers_numerics::<B>(&x.device());
    let eps = eps as f32;
    let dims = [x, y, w].map(burn_tensor::Tensor::dims);
    let made = card_op_or(
        "burn-tt:hyper_boundary",
        [
            float(x.clone())?,
            float(y.clone())?,
            float(w.clone())?,
            float(scale.clone())?,
            float(down.clone())?,
            float(up.clone())?,
            float(inject.clone())?,
        ],
        dims.each_ref().map(|dims| (&dims[..], DType::F32)),
        move |operands| under(numerics, || boundary_native(operands, shape, eps)),
        move |operands| under(numerics, || boundary_composed(operands, shape, eps)),
    );
    made.map(|made| made.map(Operand::float))
}

/// The operands of a boundary: `x`, `y`, `w`, `scale`, `down`, `up`, `inject`.
type BoundaryOperands = [TtTensor; 7];

fn boundary_native(
    [x, y, w, scale, down, up, inject]: &BoundaryOperands,
    shape: BoundaryShape,
    eps: f32,
) -> Option<[TtTensor; 3]> {
    let device = x.device;
    let weights = [down, up, inject].map(|weight| weight.to_dram());
    let formats = weights.map(|weight| match weight.buffer.storage {
        StorageFormat::F32 => Some(TileFormat::FP32),
        StorageFormat::Bfp8 => Some(TileFormat::BFP8),
        StorageFormat::Bf16 | StorageFormat::Bfp4 | StorageFormat::Bfp2 => None,
    });
    let [Some(narrow), Some(wide), Some(third)] = formats else {
        return None;
    };
    if narrow != third
        || weights.iter().any(|weight| weight.transposed)
        || !shape.fits([narrow, wide])
    {
        return None;
    }
    let BoundaryShape {
        rows,
        streams,
        hidden,
        ..
    } = shape;
    let _op = crate::report::enter("hyper_boundary", true);
    let flat = |t: &TtTensor, dims: [usize; 2]| {
        plain_dram(&TtBackend::float_reshape(t.clone(), dims.into()))
    };
    let operands = [
        flat(x, [rows, streams * hidden]),
        flat(y, [rows, hidden]),
        flat(w, [rows, streams]),
        flat(scale, [1, streams * hidden]),
    ];
    let [of_x, of_y, of_w, of_scale] = operands.each_ref().map(|t| t.buffer.id);
    let [of_down, of_up, of_inject] = weights.map(|t| t.buffer.id);
    let made = crate::server::hyper_boundary(
        device,
        HyperBoundary {
            x: of_x,
            y: of_y,
            w: of_w,
            scale: of_scale,
            eps,
            down: of_down,
            up: of_up,
            inject: of_inject,
            streams,
        },
    );
    crate::report::made(true);
    let made: [_; 3] = made.try_into().expect("a boundary's three results");
    let mut made = made.into_iter().zip([x, y, w]);
    Some(std::array::from_fn(|_| {
        let ((id, dims), like) = made.next().expect("a result for each of the three");
        TtBackend::float_reshape(device_result(device, id, dims), like.shape())
    }))
}

/// A boundary of operands that [`boundary_native`] refuses, of Burn's operations.
fn boundary_composed(operands: BoundaryOperands, shape: BoundaryShape, eps: f32) -> [TtTensor; 3] {
    let BoundaryShape {
        rows,
        streams,
        hidden,
        ..
    } = shape;
    let width = streams * hidden;
    let dims = [0, 1, 2].map(|i: usize| operands[i].shape());
    let [x, y, w, scale, down, up, inject] = operands;
    let rows_of = |t: TtTensor, cols: usize| {
        burn_float::<2>(TtBackend::float_reshape(t, [rows, cols].into()))
    };
    let (x, y, w) = (rows_of(x, width), rows_of(y, hidden), rows_of(w, streams));
    let (down, up) = (burn_float::<2>(down), burn_float::<2>(up));
    let over = streams as f64;

    let added = y.unsqueeze_dim::<3>(1) * w.unsqueeze_dim::<3>(2);
    let x_next = x + added.reshape([rows, width]);
    let groups = x_next.clone().reshape([rows, streams, hidden]);
    let mean = (groups.clone() * groups.clone()).mean_dim(2);
    let normed = groups * mean.add_scalar(eps).sqrt().recip();
    let xn = normed.reshape([rows, width]) * burn_float::<1>(scale).unsqueeze::<2>();

    let low = silu(xn.clone().matmul(down).div_scalar(over));
    let gated = crate::sigmoid(low.matmul(up)) * xn.clone();
    let mixed = gated.reshape([rows, streams, hidden]).mean_dim(1);
    let w_next = xn.matmul(burn_float::<2>(inject)).div_scalar(over);
    let w_next = crate::sigmoid(w_next).mul_scalar(2.0);

    let made = [
        device_float(x_next),
        device_float(mixed.reshape([rows, hidden])),
        device_float(w_next),
    ];
    let mut made = made.into_iter().zip(dims);
    std::array::from_fn(|_| {
        let (t, dims) = made.next().expect("a shape for each of the three");
        TtBackend::float_reshape(t, dims)
    })
}
