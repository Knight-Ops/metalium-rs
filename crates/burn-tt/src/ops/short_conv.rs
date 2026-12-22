//! A short (causal depthwise) convolution's state advanced in place (`docs/plans/inkling-loop.md`,
//! the short convolution as one op with its state in place).
//!
//! A decode step's convolution reads its window `[state, x]` (a `cat`, `[n, past + t, c]`), takes
//! its taps over it (the model's arithmetic, untouched), and leaves the window's last `past` rows
//! as the next step's state. Composed, that state is a row view of the window: a traced step then
//! repacks it into a buffer of its own and copies that over the state after the step, two more
//! ops a state (Inkling: 96 entries, ~2 ms a step on one card, profile `1796827025`). Here the
//! window's rows are written over the state's own buffer by one op (`Session::write_row_runs`)
//! where the open capture owns the state ([`crate::server::donate`]), so the step's result is the
//! state's buffer and the trace needs neither the repack nor the write-back. The bits are the
//! composition's: the same rows, moved, not computed. Elsewhere (an eager step, a state the
//! capture does not own, a shape or storage the op does not take) the caller composes.

use burn_backend::{DType, TensorMetadata};

use crate::tensor::{DramRef, TtTensor};

/// Whether the state shift is written in place ([`set_conv_one_op`]): on (inkling-loop C8, kept
/// 2026-12-09: -1.88% one card, -1.73% two); off only for gates' comparisons.
fn knob() -> &'static std::sync::atomic::AtomicBool {
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    &ON
}

/// Turn the in-place state shift off (or back on), process-wide: off, the state is the
/// window's row view and a traced step writes it back after the step, as before it. For gates'
/// comparisons only.
#[doc(hidden)]
pub fn set_conv_one_op(on: bool) {
    knob().store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether the in-place state shift is on ([`set_conv_one_op`]).
#[doc(hidden)]
pub fn conv_one_op() -> bool {
    knob().load(std::sync::atomic::Ordering::SeqCst)
}

/// `state` (`[n, past, c]`) written in place with rows `from..from + past` of each batch row of
/// `window` (`[n, w, c]`), as one op, when the open capture owns `state` and both are 32-bit
/// buffers on the card. `None` for anything else, nothing queued: the caller takes the
/// window's rows as a view.
pub(crate) fn shift_tt(state: &TtTensor, window: &TtTensor, from: usize) -> Option<TtTensor> {
    if !conv_one_op() || state.device != window.device || state.dtype() != window.dtype() {
        return None;
    }
    let (ss, ws) = (state.shape().to_vec(), window.shape().to_vec());
    let [n, past, c] = <[usize; 3]>::try_from(ss.as_slice()).ok()?;
    let [wn, w, wc] = <[usize; 3]>::try_from(ws.as_slice()).ok()?;
    if n != wn || c != wc || past == 0 || from + past > w || c == 0 {
        return None;
    }
    let words =
        |t: &TtTensor| t.is_storable() && t.storage_format() == crate::storage::StorageFormat::F32;
    if !words(state) || !words(window) || !crate::server::supports_dram(state.device) {
        return None;
    }
    // The state: a buffer of its own, plain, the open capture's to write.
    let s = state.dram()?.clone();
    if s.transposed
        || s.buffer.parent.is_some()
        || [s.buffer.rows, s.buffer.cols] != [n * past, c]
        || crate::server::donated_since(s.buffer.id).is_none()
    {
        return None;
    }
    let v = super::plain_dram(window);
    if v.buffer.storage != crate::storage::StorageFormat::F32
        || [v.buffer.rows, v.buffer.cols] != [n * w, c]
    {
        return None;
    }
    let runs: Vec<(usize, usize, usize)> = (0..n).map(|b| (b * past, b * w + from, past)).collect();
    let _op = crate::report::enter("conv/state shift", true);
    let generation =
        match crate::server::write_row_runs_into(state.device, s.buffer.id, v.buffer.id, runs) {
            Ok(g) => g,
            // Refused before anything ran (a state placed in parts on two cards): composed.
            Err(crate::TtError::Unsupported { .. }) => return None,
            Err(e) => crate::unsupported::fail("conv state shift", e),
        };
    crate::report::made(true);
    Some(TtTensor::on_device(
        DramRef::of(s.buffer.clone(), false, generation),
        state.shape(),
        state.dtype(),
        state.device,
    ))
}

/// The window's rows `from..from + past` as the next state: [`shift_tt`] where it applies, else
/// what `narrow` makes of the window (the composition).
#[cfg(feature = "fusion")]
fn shift_or_slice(state: TtTensor, window: TtTensor, from: usize) -> TtTensor {
    if let Some(t) = shift_tt(&state, &window, from) {
        return t;
    }
    let shape = window.shape().to_vec();
    let past = state.shape().to_vec()[1];
    let slices = [
        burn_backend::Slice::new(0, Some(shape[0] as isize), 1),
        burn_backend::Slice::new(from as isize, Some((from + past) as isize), 1),
        burn_backend::Slice::new(0, Some(shape[2] as isize), 1),
    ];
    super::float::float_slice(window, &slices)
}

/// A short convolution's next state, `window.narrow(1, from, past)` (`state` `[n, past, c]`,
/// `window` `[n, w, c]`, the step's `[state, x]`), written over `state`'s own buffer by one op
/// where a traced step owns the state (its replay then needs no write-back), on `TtBackend` and
/// `Tt`. Call it after the step's last read of `state` (the window's `cat`) and, for the fewest
/// barriers, after the arithmetic that reads the window: the shift then joins the run its next
/// op begins. `None` on another backend, with the shift turned off ([`set_conv_one_op`]) or for
/// a dtype or rank it does not take: the caller narrows the window.
pub fn conv_state_shift<B: burn_backend::Backend>(
    state: &burn_tensor::Tensor<B, 3>,
    window: &burn_tensor::Tensor<B, 3>,
    from: usize,
) -> Option<burn_tensor::Tensor<B, 3>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [n, past, c] = state.dims();
    let [wn, w, wc] = window.dims();
    if !conv_one_op()
        || state.dtype() != window.dtype()
        || !matches!(state.dtype(), DType::F32 | DType::BF16)
        || n != wn
        || c != wc
        || past == 0
        || from + past > w
    {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, after the window's readers queued before it, run
    // on `TtBackend` where the stream reaches it: in place where it can be, else the slice.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let f = |t: &Tensor<B, 3>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let t: Tensor<crate::Tt, 3> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fs, fw) = (f(state)?, f(window)?);
        let out = crate::fusion::custom::register(
            "burn-tt:conv_state_shift",
            vec![fs, fw],
            &[(burn_backend::Shape::new([n, past, c]), state.dtype())],
            std::sync::Arc::new(move |desc, h| {
                let ([s, w], [out]) = desc.as_fixed::<2, 1>();
                let s = h.get_float_tensor::<crate::TtBackend>(s);
                let w = h.get_float_tensor::<crate::TtBackend>(w);
                let y = shift_or_slice(s, w, from);
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 3>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |t: &Tensor<B, 3>| -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, 3> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let y = shift_tt(&f(state)?, &f(window)?, from)?;
    cast(Tensor::<crate::TtBackend, 3>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// Whether a prompt chunk's short convolution runs as one op ([`causal_conv`]): on (track 3B of
/// `docs/plans/l1-dataflow`); off only for gates' comparisons.
fn conv_knob() -> &'static std::sync::atomic::AtomicBool {
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    &ON
}

/// Turn the one-op causal convolution off (or back on), process-wide: off, [`causal_conv`]
/// declines and the caller composes it. For gates' comparisons only.
#[doc(hidden)]
pub fn set_causal_conv(on: bool) {
    conv_knob().store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether the one-op causal convolution is on ([`set_causal_conv`]).
#[doc(hidden)]
pub fn causal_conv_on() -> bool {
    conv_knob().load(std::sync::atomic::Ordering::SeqCst)
}

pub use tt_kernels::causal_conv::Epilogue as ConvEpilogue;

/// `epilogue` of the causal depthwise convolution of `x` (`[1, t, c]`) after the `past = (k -
/// 1) dilation` rows of `state` (`[1, past, c]`), with `taps` (`[1, k, c]`, row `j` the window's
/// `j`th input, the oldest first) at `dilation`: `y[i] = sum_j taps[j] [state, x][i + j
/// dilation]`, summed in tap order, as one op on the card (`Session::causal_conv`), bit for bit
/// the composition `cat`, slices, `x * tap` and `acc + product` a tap, then the epilogue's ops
/// (`silu`; or `(y + x) / scale`). The window is never materialized. The state is read, not
/// advanced. All F32, one sequence, 2..=4 taps carrying at most 32 rows; `None` for anything else,
/// on another backend, or with the op turned off ([`set_causal_conv`]): the caller composes it.
pub fn causal_conv<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 3>,
    state: &burn_tensor::Tensor<B, 3>,
    taps: &burn_tensor::Tensor<B, 3>,
    dilation: usize,
    epilogue: ConvEpilogue,
) -> Option<burn_tensor::Tensor<B, 3>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [n, t, c] = x.dims();
    let [sn, past, sc] = state.dims();
    let [wn, k, wc] = taps.dims();
    let fits = causal_conv_on()
        && n == 1
        && sn == 1
        && wn == 1
        && sc == c
        && wc == c
        && t > 0
        && c > 0
        && tt_kernels::causal_conv::takes(k, dilation)
        && past == (k - 1) * dilation
        && [x.dtype(), state.dtype(), taps.dtype()] == [DType::F32; 3];
    if !fits {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let f = |t: &Tensor<B, 3>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let t: Tensor<crate::Tt, 3> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fx, fs, fw) = (f(x)?, f(state)?, f(taps)?);
        let out = crate::fusion::custom::register(
            "burn-tt:causal_conv",
            vec![fx, fs, fw],
            &[(burn_backend::Shape::new([1, t, c]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, s, w], [out]) = desc.as_fixed::<3, 1>();
                let mut g = |id| {
                    Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(id),
                    ))
                };
                let (x, s, w) = (g(x), g(s), g(w));
                let y = causal_conv(&x, &s, &w, dilation, epilogue)
                    .expect("a causal convolution the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float convolution")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 3>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |t: &Tensor<B, 3>| -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, 3> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let (tx, ts, tw) = (f(x)?, f(state)?, f(taps)?);
    let device = tx.device;
    if ts.device != device
        || tw.device != device
        || ![&tx, &ts, &tw].iter().all(|t| t.is_stored_f32())
        || !crate::server::supports_dram(device)
    {
        return None;
    }
    let _op = crate::report::enter("conv/causal", true);
    let (dx, x_cols) = column_window(&tx);
    let (ds, dw) = (super::plain_dram(&ts), super::plain_dram(&tw));
    let (id, dims) = crate::server::causal_conv(
        device,
        dx.buffer.id,
        x_cols,
        ds.buffer.id,
        dw.buffer.id,
        dilation,
        epilogue,
    );
    crate::report::made(true);
    let y = super::device_result_shaped(
        device,
        id,
        dims,
        burn_backend::Shape::new([1, t, c]),
        DType::F32,
    );
    cast(Tensor::<crate::TtBackend, 3>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// The buffer a `[1, t, c]` F32 tensor is read from, and the column window of it the tensor is:
/// a view that is whole rows of a tile-aligned column block of its buffer, in row-major order (a
/// column slice of a joined projection, `split_columns`' parts), is read where it lies; anything
/// else as a plain matrix ([`super::plain_dram`], which materialises a view), its window all of it.
/// The conv and its carry read the window through the buffer's own reference
/// (`tt_kernels::causal_conv::Cols`), so a slice costs no copy.
fn column_window(t: &TtTensor) -> (DramRef, Option<tt_kernels::causal_conv::Cols>) {
    let shape = t.shape().to_vec();
    let window = wrappers_gone().then(|| super::block_view(t)).flatten();
    let window = window.and_then(|(v, [rows, cols])| {
        let plain = crate::views::plain_strides(&shape);
        let row_major = shape
            .iter()
            .zip(&v.strides)
            .zip(&plain)
            .all(|((&n, s), p)| n == 1 || s == p);
        let src = &v.src.buffer;
        (row_major
            && v.base[0] == 0
            && v.base[1] % 32 == 0
            && rows == src.rows
            && src.parent.is_none())
        .then(|| {
            (
                v.src.current().clone(),
                tt_kernels::causal_conv::Cols {
                    first: v.base[1],
                    cols,
                },
            )
        })
    });
    match window {
        Some((d, cols)) => (d, Some(cols)),
        None => (super::plain_dram(t), None),
    }
}

/// Whether the convolution reads a column slice where it lies and a padded chunk's carry runs as
/// one op ([`column_window`], [`window_rows`]): on unless `TT_PROBE_CONV_WRAPPERS=0`, which
/// restores the slice's copy and the composed carry for the card A/B
/// (perf/conv-wrappers). Gate-only: deleted with the A/B's verdict.
fn wrappers_gone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_PROBE_CONV_WRAPPERS").map_or(true, |v| v != "0"))
}

/// The rows of a short convolution's window `[state, x]` (`state` `[1, past, c]`, `x` `[1, t,
/// c]`) that a padded chunk's next state takes, `rows` (`[past]`, window positions, ascending:
/// the `past` before the chunk's padding), and, on the card, the one op's index tile
/// ([`window_rows`], `tt_kernels::causal_conv::carry_index`'s layout), made once a chunk and
/// shared by every convolution of it.
#[derive(Clone, Debug)]
pub struct WindowRows<B: burn_backend::Backend> {
    pub rows: burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    index: Option<burn_tensor::Tensor<B, 2, burn_tensor::Int>>,
}

impl<B: burn_backend::Backend> WindowRows<B> {
    /// The window rows `rows` (`[past]`). The card's index tile only on `TtBackend` and `Tt`, and
    /// for a state of at most `tt_kernels::causal_conv::MAX_CARRY` rows: rows `0..past` the
    /// merge's picks, `c + 32` where a row comes from `x`; then `x`'s rows `rows - past` (clamped
    /// at 0) and the state's `rows` (clamped at `past - 1`), each valid whichever source the
    /// merge keeps.
    pub fn new(rows: burn_tensor::Tensor<B, 1, burn_tensor::Int>) -> Self {
        use burn_tensor::{Int, Tensor};
        use std::any::TypeId;
        let past = rows.dims()[0];
        let card = TypeId::of::<B>() == TypeId::of::<crate::TtBackend>();
        #[cfg(feature = "fusion")]
        let card = card || TypeId::of::<B>() == TypeId::of::<crate::Tt>();
        let takes =
            card && wrappers_gone() && (1..=tt_kernels::causal_conv::MAX_CARRY).contains(&past);
        let index = takes.then(|| {
            let device = rows.device();
            let from_x = rows.clone().sub_scalar(past as i64).clamp_min(0);
            let from_state = rows.clone().clamp_max(past as i64 - 1);
            let pick = Tensor::<B, 1, Int>::arange(0..32, &device)
                .reshape([1, 32])
                .expand([past, 32])
                + rows
                    .clone()
                    .greater_equal_elem(past as i64)
                    .int()
                    .mul_scalar(32)
                    .reshape([past, 1])
                    .expand([past, 32]);
            let row = |t: Tensor<B, 1, Int>| {
                Tensor::cat(vec![t, Tensor::zeros([32 - past], &device)], 0).reshape([1, 32])
            };
            Tensor::cat(vec![pick, row(from_x), row(from_state)], 0)
        });
        WindowRows { rows, index }
    }
}

/// `state`'s next value for a padded chunk: the rows `rows` names of the window `[state, x]`
/// (`state` `[1, past, c]`, `x` `[1, t, c]`, both F32), as one op on the card
/// (`Session::conv_carry`): `x` read where it lies, a column slice of a joined projection
/// included, its indices made once a chunk ([`WindowRows::new`]). Bit for bit the window's row
/// select and the composition of `select`s and `mask_where`: the same datums, moved. `None` on
/// another backend, with the one-op convolution turned off ([`set_causal_conv`]), or for a shape
/// or dtype it does not take: the caller composes it.
pub fn window_rows<B: burn_backend::Backend>(
    state: &burn_tensor::Tensor<B, 3>,
    x: &burn_tensor::Tensor<B, 3>,
    rows: &WindowRows<B>,
) -> Option<burn_tensor::Tensor<B, 3>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [n, t, c] = x.dims();
    let [sn, past, sc] = state.dims();
    let index = rows.index.as_ref()?;
    let fits = causal_conv_on()
        && n == 1
        && sn == 1
        && sc == c
        && t > 0
        && c > 0
        && rows.rows.dims() == [past]
        && index.dims() == [past + 2, 32]
        && [x.dtype(), state.dtype()] == [DType::F32; 2];
    if !fits {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let f = |t: &Tensor<B, 3>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let t: Tensor<crate::Tt, 3> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let i: Tensor<crate::Tt, 2, Int> = cast(index.clone())?;
        let out = crate::fusion::custom::register(
            "burn-tt:conv_carry",
            vec![f(x)?, f(state)?, i.into_primitive()],
            &[(burn_backend::Shape::new([1, past, c]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, s, i], [out]) = desc.as_fixed::<3, 1>();
                let mut g = |id| {
                    Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(id),
                    ))
                };
                let (x, s) = (g(x), g(s));
                let i = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(i),
                );
                let y = carry_tt(&x, &s, &i).expect("a convolution carry the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float state")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 3>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let (x, s, i): (Tensor<crate::TtBackend, 3>, Tensor<crate::TtBackend, 3>, _) =
        (cast(x.clone())?, cast(state.clone())?, cast(index.clone())?);
    cast(carry_tt(&x, &s, &i)?)
}

/// [`window_rows`] on `TtBackend`'s tensors, checked as it runs.
fn carry_tt(
    x: &burn_tensor::Tensor<crate::TtBackend, 3>,
    state: &burn_tensor::Tensor<crate::TtBackend, 3>,
    index: &burn_tensor::Tensor<crate::TtBackend, 2, burn_tensor::Int>,
) -> Option<burn_tensor::Tensor<crate::TtBackend, 3>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    let (TensorPrimitive::Float(tx), TensorPrimitive::Float(ts)) =
        (x.clone().into_primitive(), state.clone().into_primitive())
    else {
        return None;
    };
    let ti = index.clone().into_primitive();
    let device = tx.device;
    if ts.device != device
        || ti.device != device
        || ![&tx, &ts].iter().all(|t| t.is_stored_f32())
        || ti.dtype() != DType::I32
        || !crate::server::supports_dram(device)
    {
        return None;
    }
    let past = ts.shape().to_vec()[1];
    let c = tx.shape().to_vec()[2];
    let _op = crate::report::enter("conv/carry", true);
    let (dx, x_cols) = column_window(&tx);
    let (ds, di) = (super::plain_dram(&ts), super::plain_dram(&ti));
    let (id, dims) =
        crate::server::conv_carry(device, dx.buffer.id, x_cols, ds.buffer.id, di.buffer.id);
    crate::report::made(true);
    let y = super::device_result_shaped(
        device,
        id,
        dims,
        burn_backend::Shape::new([1, past, c]),
        DType::F32,
    );
    Some(Tensor::<crate::TtBackend, 3>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}
