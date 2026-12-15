//! The short (causal depthwise) convolution's window and state, shared by every model that
//! carries one across decode steps: Inkling's key, value, attention and MLP convolutions
//! ([`crate::inkling`]), Gated DeltaNet's (Qwen3.5 and Qwen4, [`crate::qwen35`]) and Qwen4's
//! n-gram layer ([`crate::qwen4`]).
//!
//! A step reads its window `[state, x]` ([`window`]), takes the model's taps over it (each model's
//! own arithmetic, in its own order), and leaves the window's last `kernel - 1` rows as the next
//! state ([`advance`]). On the card, inside a traced step that owns the state, the advance is one
//! op writing those rows over the state's own buffer (`burn_tt::conv_state_shift`), so a replay
//! needs no write-back of it; everywhere else it is the window's rows as a view, as before. The
//! bits are the same either way (`docs/plans/inkling-loop.md`, the short convolution as one op
//! with its state in place).

use burn::tensor::{backend::Backend, DType, Int, Tensor};

/// The inputs a step's windows read: the `kernel - 1` carried in `state` (`[n, past, c]`) then
/// the step's `x` (`[n, t, c]`), `[n, past + t, c]`.
pub fn window<B: Backend>(state: &Tensor<B, 3>, x: Tensor<B, 3>) -> Tensor<B, 3> {
    Tensor::cat(vec![state.clone(), x], 1)
}

/// `state` advanced past a step of `t` inputs: `window`'s ([`window`]) last `past` rows. Call it
/// after the step's arithmetic on the window: in place there, the shift joins the run the next
/// op begins.
pub fn advance<B: Backend>(state: &mut Tensor<B, 3>, window: &Tensor<B, 3>, t: usize) {
    let past = state.dims()[1];
    *state = burn_tt::conv_state_shift(state, window, t)
        .unwrap_or_else(|| window.clone().narrow(1, t, past));
}

/// Inkling's short convolution (`Inkling2LoopShortConvolution`): a depthwise causal convolution
/// of `x` (`[1, t, c]`) after the `kernel - 1` inputs in `state` (`[1, kernel - 1, c]`), whose
/// taps are `taps` (`[1, kernel, c]`, row `j` the window's `j`th input, the oldest first) plus, for each token, `extra(j)` (`[1, t, c]`, the dynamic taps), plus `x`,
/// divided by `scale`; `state` becomes the last `kernel - 1` inputs (or what `carry` selects of
/// `[state, x]`'s rows: a padded chunk's). One token's window is one product and one sum.
pub fn residual<B: Backend>(
    x: Tensor<B, 3>,
    state: &mut Tensor<B, 3>,
    taps: Tensor<B, 3>,
    extra: Option<&dyn Fn(usize) -> Tensor<B, 3>>,
    scale: f64,
    carry: Option<&Tensor<B, 1, Int>>,
) -> Tensor<B, 3> {
    let [n, t, c] = x.dims();
    let [_, kernel, _] = taps.dims();
    let past = kernel - 1;
    let x = x.cast(DType::F32);
    let padded = window(state, x.clone());
    let out = if t == 1 {
        let taps = match extra {
            None => taps,
            Some(extra) => taps + Tensor::cat((0..kernel).map(extra).collect(), 1),
        };
        (padded.clone() * taps).sum_dim(1)
    } else {
        let tap = |j: usize| {
            let row = taps.clone().narrow(1, j, 1);
            match extra {
                None => row,
                Some(extra) => row + extra(j),
            }
        };
        let mut out = padded.clone().narrow(1, 0, t) * tap(0);
        for j in 1..kernel {
            out = out + padded.clone().narrow(1, j, t) * tap(j);
        }
        out
    };
    let y = (out + x).div_scalar(scale);
    // The next state after the window's last reader: in place on the card where it can be.
    match carry {
        None => advance(state, &padded, t),
        Some(rows) => {
            *state = padded
                .reshape([past + t, c])
                .select(0, rows.clone())
                .reshape([n, past, c])
        }
    }
    y
}

/// Gated DeltaNet's short convolution (Qwen3.5, Qwen4): the depthwise causal convolution of `x`
/// (`[n, t, c]`) after the `kernel - 1` inputs in `state`, whose taps are `taps` (`[1, kernel,
/// c]`, the window's oldest input's first), then SiLU, in `taps`' dtype; `state` becomes the last
/// `kernel - 1` inputs, or, for a padded chunk, the rows of `[state, x]` that `carry` selects (the
/// last `kernel - 1` before its padding rows).
pub fn silu<B: Backend>(
    x: Tensor<B, 3>,
    state: &mut Tensor<B, 3>,
    taps: Tensor<B, 3>,
    carry: Option<&Tensor<B, 1, Int>>,
) -> Tensor<B, 3> {
    use burn::tensor::activation::silu;
    let [n, t, c] = x.dims();
    let [_, kernel, _] = taps.dims();
    let padded = window(state, x.cast(taps.dtype()));
    let past = kernel - 1;
    // `out[i] = sum_j taps[j] padded[i + j]` (a cross-correlation, as `conv1d`): for one token,
    // its window times the taps summed over the window, two ops; for more, in tap order.
    let y = if t == 1 {
        silu((padded.clone() * taps).sum_dim(1))
    } else {
        let tap = |j: usize| taps.clone().slice([0..1, j..j + 1, 0..c]);
        let mut out = padded.clone().slice([0..n, 0..t, 0..c]) * tap(0);
        for j in 1..kernel {
            out = out + padded.clone().slice([0..n, j..j + t, 0..c]) * tap(j);
        }
        silu(out)
    };
    // The next state after the window's last reader: in place on the card where it can be.
    match carry {
        None => advance(state, &padded, t),
        Some(rows) => {
            *state = padded
                .reshape([past + t, c])
                .select(0, rows.clone())
                .reshape([n, past, c])
        }
    }
    y
}
