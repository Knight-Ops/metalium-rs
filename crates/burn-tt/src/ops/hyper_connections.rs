//! Hyper-connection reads and writes as fused ops.

use super::card_op::{card_op, float};
use super::*;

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
            let [dx, dy, dw, ds] = [&x, &y, &w, &scale].map(plain_dram);
            let made = crate::server::hyper_write_norm(
                device,
                dx.buffer.id,
                dy.buffer.id,
                dw.buffer.id,
                ds.buffer.id,
                streams,
                eps,
            );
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
