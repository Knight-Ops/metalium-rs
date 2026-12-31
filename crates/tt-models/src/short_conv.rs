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
//! bits are the same either way (`crates/tt-models/src/inkling/README.md`, the short convolution as one op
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

/// The window rows a padded chunk's next state takes (`[past]`, window positions), and their
/// reads, made once a chunk and shared by its convolutions ([`burn_tt::WindowRows`]).
pub type Carry<B> = burn_tt::WindowRows<B>;

/// [`Carry`] of the `past` window rows after a chunk's last real row `last` (`[1]`): `last + 1 ..
/// last + 1 + past`, the inputs that end at the prompt's last token.
pub fn carry<B: Backend>(
    positions: &Tensor<B, 1, Int>,
    last: &Tensor<B, 1, Int>,
    past: usize,
) -> Carry<B> {
    burn_tt::WindowRows::new(
        positions.clone().narrow(0, 0, past) + last.clone().add_scalar(1).expand([past]),
    )
}

/// `state` advanced past a step's `x` (`[n, t, c]`) without its window: the window's last `past`
/// rows, or the rows `carry` selects of it (window positions), taken from `x` and the state where
/// they lie -- the same rows, moved, so the bits [`advance`] or a `select` of the window would
/// give: one op on the card ([`burn_tt::window_rows`]), else two `select`s and a `mask_where`. For
/// a step whose window is never built ([`burn_tt::causal_conv`]). A step shorter than its state,
/// without `carry`, builds the window (`past + t` rows) and advances that.
pub fn advance_past<B: Backend>(
    state: &mut Tensor<B, 3>,
    x: Tensor<B, 3>,
    carry: Option<&Carry<B>>,
) {
    let [n, past, c] = state.dims();
    let t = x.dims()[1];
    match carry {
        None if t >= past => {
            *state = burn_tt::conv_state_shift(state, &x, t - past)
                .unwrap_or_else(|| x.narrow(1, t - past, past));
        }
        None => {
            let padded = window(state, x);
            advance(state, &padded, t);
        }
        Some(rows) => {
            if let Some(next) = burn_tt::window_rows(state, &x, rows) {
                *state = next;
                return;
            }
            let rows = &rows.rows;
            // Window row `p` is `x`'s row `p - past`, or the state's row `p` below `past`.
            let from_x = x.select(1, rows.clone().sub_scalar(past as i64).clamp_min(0));
            let from_state = state
                .clone()
                .select(1, rows.clone().clamp_max(past as i64 - 1));
            let carried = rows
                .clone()
                .lower_elem(past as i64)
                .reshape([1, past, 1])
                .expand([n, past, c]);
            *state = from_x.mask_where(carried, from_state);
        }
    }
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
    carry: Option<&Carry<B>>,
) -> Tensor<B, 3> {
    let [n, t, c] = x.dims();
    let [_, kernel, _] = taps.dims();
    let past = kernel - 1;
    let x = x.cast(DType::F32);
    // A chunk's, as one op where the card takes it: the window never built.
    if t > 1 && extra.is_none() {
        let epilogue = burn_tt::ConvEpilogue::Residual(scale as f32);
        if let Some(y) = burn_tt::causal_conv(&x, state, &taps, 1, epilogue) {
            advance_past(state, x, carry);
            return y;
        }
    }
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
                .select(0, rows.rows.clone())
                .reshape([n, past, c]);
        }
    }
    y
}

/// What a convolution leaves in its `state` ([`silu`], Qwen4's n-gram layer).
#[derive(Clone, Debug)]
pub enum After<B: Backend> {
    /// The window's last inputs.
    Advanced,
    /// A padded chunk's: the inputs that end at its prompt's last token.
    Ending(Carry<B>),
    /// The pass's own inputs `[n, t, c]`, the state it started from being left as it is, never
    /// written over: a pass of tokens that may yet be refused.
    Inputs,
}

impl<B: Backend> After<B> {
    /// The window's rows `carry`, or its last.
    pub fn carry(carry: Option<&Carry<B>>) -> Self
    where
        Carry<B>: Clone,
    {
        carry.map_or(After::Advanced, |rows| After::Ending(rows.clone()))
    }

    /// `state` after a pass of `x` whose window was never built ([`advance_past`]).
    pub(crate) fn advance(&self, state: &mut Tensor<B, 3>, x: Tensor<B, 3>) {
        match self {
            After::Advanced => advance_past(state, x, None),
            After::Ending(rows) => advance_past(state, x, Some(rows)),
            After::Inputs => *state = x,
        }
    }
}

/// Gated DeltaNet's short convolution (Qwen3.5, Qwen4): the depthwise causal convolution of `x`
/// (`[n, t, c]`) after the `kernel - 1` inputs in `state`, whose taps are `taps` (`[1, kernel,
/// c]`, the window's oldest input's first), then SiLU, in `taps`' dtype; `state` becomes what
/// `after` says.
pub fn silu<B: Backend>(
    x: Tensor<B, 3>,
    state: &mut Tensor<B, 3>,
    taps: Tensor<B, 3>,
    after: &After<B>,
) -> Tensor<B, 3> {
    use burn::tensor::activation::silu;
    let [n, t, c] = x.dims();
    let [_, kernel, _] = taps.dims();
    let x = x.cast(taps.dtype());
    // A chunk's, as one op where the card takes it: the window never built. One token's keeps its
    // sum over the window (another order).
    if t > 1 {
        let epilogue = burn_tt::ConvEpilogue::Silu;
        if let Some(y) = burn_tt::causal_conv(&x, state, &taps, 1, epilogue) {
            after.advance(state, x);
            return y;
        }
    }
    let padded = window(state, x.clone());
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
    match after {
        After::Advanced => advance(state, &padded, t),
        After::Inputs => *state = x,
        After::Ending(rows) => {
            *state = padded
                .reshape([past + t, c])
                .select(0, rows.rows.clone())
                .reshape([n, past, c]);
        }
    }
    y
}
