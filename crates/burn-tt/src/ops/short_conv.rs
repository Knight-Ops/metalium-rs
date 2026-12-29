//! A short (causal depthwise) convolution's state advanced in place (`crates/tt-models/src/inkling/README.md`):
//! the short convolution as one op with its state in place.
//!
//! A decode step's convolution reads its window `[state, x]` (a `cat`, `[n, past + t, c]`), takes
//! its taps over it (the model's arithmetic, untouched), and leaves the window's last `past` rows
//! as the next step's state. Composed, that state is a row view of the window: a traced step then
//! repacks it into a buffer of its own and copies that over the state after the step, two more
//! ops a state. Here the
//! window's rows are written over the state's own buffer by one op (`Session::write_row_runs`)
//! where the open capture owns the state ([`crate::server::donate`]), so the step's result is the
//! state's buffer and the trace needs neither the repack nor the write-back. The bits are the
//! composition's: the same rows, moved, not computed. Elsewhere (an eager step, a state the
//! capture does not own, a shape or storage the op does not take) the caller composes.

use burn_backend::{DType, TensorMetadata};
use burn_tensor::{Int, Tensor};

use super::card_op::{card_op, card_op_or, float, int, on_card};
use crate::tensor::{DramRef, TtTensor};

/// Whether the state shift is written in place ([`set_conv_one_op`]): on; off only for gates'
/// comparisons.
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

/// The rows `from..from + past` of each batch row of `window`, as `narrow` makes them.
fn rows_of(window: TtTensor, from: usize, past: usize) -> TtTensor {
    let shape = window.shape();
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
    state: &Tensor<B, 3>,
    window: &Tensor<B, 3>,
    from: usize,
) -> Option<Tensor<B, 3>> {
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
    // In `Tt`'s fusion stream it runs after the window's readers queued before it.
    let made = card_op_or(
        "burn-tt:conv_state_shift",
        [float(state.clone())?, float(window.clone())?],
        [(&[n, past, c], state.dtype())],
        move |[state, window]| shift_tt(state, window, from).map(|y| [y]),
        move |[_, window]| [rows_of(window, from, past)],
    );
    made.map(|[y]| y.float())
}

/// Whether a prompt chunk's short convolution runs as one op ([`causal_conv`]): on; off
/// only for gates' comparisons.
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
    x: &Tensor<B, 3>,
    state: &Tensor<B, 3>,
    taps: &Tensor<B, 3>,
    dilation: usize,
    epilogue: ConvEpilogue,
) -> Option<Tensor<B, 3>> {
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
    let made = card_op(
        "burn-tt:causal_conv",
        [
            float(x.clone())?,
            float(state.clone())?,
            float(taps.clone())?,
        ],
        [(&[1, t, c], DType::F32)],
        move |[x, state, taps]| {
            let device = x.device;
            if !causal_conv_on()
                || state.device != device
                || taps.device != device
                || ![x, state, taps].iter().all(|t| t.is_stored_f32())
                || !crate::server::supports_dram(device)
            {
                return None;
            }
            let _op = crate::report::enter("conv/causal", true);
            let (dx, x_cols) = column_window(x);
            let (ds, dw) = (super::plain_dram(state), super::plain_dram(taps));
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
            let shape = burn_backend::Shape::new([1, t, c]);
            Some([super::device_result_shaped(
                device,
                id,
                dims,
                shape,
                DType::F32,
            )])
        },
    );
    made.map(|[y]| y.float())
}

/// The buffer a `[1, t, c]` F32 tensor is read from, and the column window of it the tensor is:
/// a view that is whole rows of a tile-aligned column block of its buffer, in row-major order (a
/// column slice of a joined projection, `split_columns`' parts), is read where it lies; anything
/// else as a plain matrix ([`super::plain_dram`], which materialises a view), its window all of it.
/// The conv and its carry read the window through the buffer's own reference
/// (`tt_kernels::causal_conv::Cols`), so a slice costs no copy.
fn column_window(t: &TtTensor) -> (DramRef, Option<tt_kernels::causal_conv::Cols>) {
    let shape = t.shape().to_vec();
    let window = super::block_view(t).and_then(|(v, [rows, cols])| {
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

/// The rows of a short convolution's window `[state, x]` (`state` `[1, past, c]`, `x` `[1, t,
/// c]`) that a padded chunk's next state takes, `rows` (`[past]`, window positions, ascending:
/// the `past` before the chunk's padding), and, on the card, the one op's index tile
/// ([`window_rows`], `tt_kernels::causal_conv::carry_index`'s layout), made once a chunk and
/// shared by every convolution of it.
#[derive(Clone, Debug)]
pub struct WindowRows<B: burn_backend::Backend> {
    pub rows: Tensor<B, 1, Int>,
    index: Option<Tensor<B, 2, Int>>,
}

impl<B: burn_backend::Backend> WindowRows<B> {
    /// The window rows `rows` (`[past]`). The card's index tile only on `TtBackend` and `Tt`, and
    /// for a state of at most `tt_kernels::causal_conv::MAX_CARRY` rows: rows `0..past` the
    /// merge's picks, `c + 32` where a row comes from `x`; then `x`'s rows `rows - past` (clamped
    /// at 0) and the state's `rows` (clamped at `past - 1`), each valid whichever source the
    /// merge keeps.
    pub fn new(rows: Tensor<B, 1, Int>) -> Self {
        let past = rows.dims()[0];
        let takes = on_card::<B>() && (1..=tt_kernels::causal_conv::MAX_CARRY).contains(&past);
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
    state: &Tensor<B, 3>,
    x: &Tensor<B, 3>,
    rows: &WindowRows<B>,
) -> Option<Tensor<B, 3>> {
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
    let made = card_op(
        "burn-tt:conv_carry",
        [float(x.clone())?, float(state.clone())?, int(index.clone())],
        [(&[1, past, c], DType::F32)],
        move |[x, state, index]| {
            let device = x.device;
            if state.device != device
                || index.device != device
                || ![x, state].iter().all(|t| t.is_stored_f32())
                || index.dtype() != DType::I32
                || !crate::server::supports_dram(device)
            {
                return None;
            }
            let _op = crate::report::enter("conv/carry", true);
            let (dx, x_cols) = column_window(x);
            let (ds, di) = (super::plain_dram(state), super::plain_dram(index));
            let (id, dims) =
                crate::server::conv_carry(device, dx.buffer.id, x_cols, ds.buffer.id, di.buffer.id);
            crate::report::made(true);
            let shape = burn_backend::Shape::new([1, past, c]);
            Some([super::device_result_shaped(
                device,
                id,
                dims,
                shape,
                DType::F32,
            )])
        },
    );
    made.map(|[y]| y.float())
}
