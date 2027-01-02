//! Which way an operation runs where it has two: as one op on the card, or as the ops that one stands
//! for. Every switch is on, and turned off only by a gate or a bench that compares the two ways.
//!
//! They are the process's, not an argument or a device's setting, because the caller of an operation
//! does not run it: a fused one is built and run on the device's fusion thread, from a description that
//! holds tensors and scalars alone. Reading one is a relaxed load. Set one before what it is for is
//! queued, and back after that has run.
//!
//! The crate's other state that changes what runs, each beside what it is for:
//!
//! | State | Set by | Why it is the process's |
//! |---|---|---|
//! | `numerics`, `matmul_mode`, `scope` | [`with_numerics`](crate::with_numerics), [`with_matmul_mode`](crate::with_matmul_mode) | a scope of the calling thread, kept by stream for the fusion thread |
//! | `report` | [`set_strict`](crate::set_strict), [`with_report`](crate::with_report) | refuses or counts fallbacks on any thread; counts change no result |
//! | `registry`, `server::attachments` | [`set_default_engine`](crate::set_default_engine), [`attach`](crate::attach()) | Burn names a device by its number, so its server is found by that |
//! | `trace` (`BUILDS_STOPPED`) | [`stop_builds`](crate::stop_builds) | a process that is to end stops every build in it |
//! | `ops::exact_matmul` (`CHUNK_PRODUCTS`), `ops::accurate_matmul` (`OFFSET`, `LEAD_SHIFT`) | their `set_*` | sizes that a gate varies, read where the product runs |
//! | `random` | Burn's `seed` | Burn seeds a device, not a call |
//! | `tp::layout` (`HALVES`) | [`set_row_parallel_halves`](crate::tp::set_row_parallel_halves) | read as a weight is placed, wherever a model loads it |
//!
//! What is left are counters, names of buffers, caches, and the wrong rules a gate asks for (`probe_*`).

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::LazyLock;

use crate::config::BurnTtConfig;

/// Whether an operation runs as one op.
struct Switch(AtomicBool);

impl Switch {
    const fn on() -> Self {
        Self(AtomicBool::new(true))
    }

    fn set(&self, on: bool) {
        self.0.store(on, Relaxed);
    }

    fn is_on(&self) -> bool {
        self.0.load(Relaxed)
    }
}

static ARGMAX_ROW: Switch = Switch::on();

/// Whether a row's argmax is one op (`Session::argmax_row`).
pub(crate) fn argmax_row() -> bool {
    ARGMAX_ROW.is_on()
}

/// Turn a row's argmax as one op off (or back on), process-wide: off, it is the composition of
/// predicates, masks and reductions.
#[doc(hidden)]
pub fn set_argmax_row(on: bool) {
    ARGMAX_ROW.set(on);
}

static ATTENTION_GRADIENT: Switch = Switch::on();

/// Whether attention's backward pass is one op and two products (`Session::attention_gradient`).
pub(crate) fn attention_gradient() -> bool {
    ATTENTION_GRADIENT.is_on()
}

/// Turn attention's backward pass as one op off (or back on), process-wide: off, it is composed of Burn's
/// operations, bit for bit the same for finite operands.
#[doc(hidden)]
pub fn set_attention_gradient(on: bool) {
    ATTENTION_GRADIENT.set(on);
}

static ATTENTION_ROWS: Switch = Switch::on();

/// Whether attention for a few query rows a key/value head is one op (`Session::attention_rows`).
pub(crate) fn attention_rows() -> bool {
    ATTENTION_ROWS.is_on()
}

/// Turn attention as one op for a decode step's rows off (or back on), process-wide: off, it is the
/// composition of products, scale, mask and softmax.
#[doc(hidden)]
pub fn set_attention_rows(on: bool) {
    ATTENTION_ROWS.set(on);
}

/// Which rows take attention's softmax as one op, as `TT_SOFTMAX_ROWS` says it. `u8`, to be stored in
/// an atomic.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SoftmaxRows {
    Off = 0,
    On = 1,
    Auto = 2,
}

impl SoftmaxRows {
    fn from_stored(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::On,
            _ => Self::Auto,
        }
    }
}

static SOFTMAX_ROWS: LazyLock<AtomicU8> =
    LazyLock::new(|| AtomicU8::new(BurnTtConfig::get().softmax_rows as u8));

/// When attention's scale, mask and softmax run as one op over each row of the scores
/// (`Session::softmax_rows`): `Auto` by default, on rows too long for one reduction run, where the
/// composition's maximum and sum each stream the row through GDDR again on a unit a tile row
/// (`tensor::reduce_chunked`); `TT_SOFTMAX_ROWS=1` on every row it takes, `0` never. On short rows the
/// composition's own reductions read each row once on every unit, and the one op measured slower there
/// (`docs/guide/attention.md`).
pub(crate) fn softmax_rows() -> SoftmaxRows {
    SoftmaxRows::from_stored(SOFTMAX_ROWS.load(Relaxed))
}

/// Turn attention's softmax as one op on for every row it takes (`true`) or off (`false`),
/// process-wide: off, the scale and mask, the maximum, `SUB_EXP`, the sum and `DIV` are ops of their
/// own. [`set_softmax_rows_auto`] restores the default.
#[doc(hidden)]
pub fn set_softmax_rows(on: bool) {
    let when = if on {
        SoftmaxRows::On
    } else {
        SoftmaxRows::Off
    };
    SOFTMAX_ROWS.store(when as u8, Relaxed);
}

/// Attention's softmax as one op on long rows only, the default.
#[doc(hidden)]
pub fn set_softmax_rows_auto() {
    SOFTMAX_ROWS.store(SoftmaxRows::Auto as u8, Relaxed);
}

static SOFTMAX_SHORT: Switch = Switch::on();

/// Whether Burn's plain softmax over rows of at most `32 tt_kernels::tensor::SOFTMAX_SHORT_TILES`
/// columns is one op (`Session::softmax_short`: the maximum, `SUB_EXP`, the sum and `DIV` in one job a
/// tile row, its padding zeroed), called on `TtBackend` or fused on `Tt` (`fusion::chain::SOFTMAX`):
/// `docs/guide/kernel-fusion.md`.
pub(crate) fn softmax_short() -> bool {
    SOFTMAX_SHORT.is_on()
}

/// Turn the short-row softmax as one op off (or back on), process-wide.
#[doc(hidden)]
pub fn set_softmax_short(on: bool) {
    SOFTMAX_SHORT.set(on);
}

static PICK_NORMALIZE: Switch = Switch::on();

/// Whether a router's weights from its picks -- Burn's `x.gather(last, ids)`, its `sum_dim`, an
/// optional `add_scalar(eps)`, the division by that column and an optional `mul_scalar(scale)` -- are
/// one op on `Tt` (`fusion::chain::PICK_NORMALIZE`, `Session::pick_normalize`: the picks and the four
/// kernels in one job a tile row): `docs/guide/mixture-of-experts.md`.
#[doc(hidden)]
pub fn pick_normalize() -> bool {
    PICK_NORMALIZE.is_on()
}

/// Turn a router's picks and their normalisation as one op off (or back on), process-wide.
#[doc(hidden)]
pub fn set_pick_normalize(on: bool) {
    PICK_NORMALIZE.set(on);
}

static ROUTE_JOINED: Switch = Switch::on();

/// Whether a router runs joined (`docs/guide/mixture-of-experts.md`, "The router"): its scores --
/// `(x * w).sum_dim(0)`, `x` a column -- as one op on `Tt` (`fusion::chain::SUM_PRODUCTS`,
/// `Session::sum_products_rows`), and its top-k with the pick normalised as one
/// ([`top_k_pick_normalize`](crate::top_k_pick_normalize)).
#[doc(hidden)]
pub fn route_joined() -> bool {
    ROUTE_JOINED.is_on()
}

/// Turn a router's joined ops off (or back on), process-wide.
#[doc(hidden)]
pub fn set_route_joined(on: bool) {
    ROUTE_JOINED.set(on);
}

static KV_WRITE_FUSED: Switch = Switch::on();

/// Whether a one-row write whose values lie as a row's segments is the segment scatter
/// (`Session::scatter_row_segments_into`), of those it takes.
#[doc(hidden)]
pub fn kv_write_fused() -> bool {
    KV_WRITE_FUSED.is_on()
}

/// Turn the segment scatter of a KV cache's write off (or back on), process-wide: off, values that lie
/// as a row's segments are repacked into the row and row-scattered.
#[doc(hidden)]
pub fn set_kv_write_fused(on: bool) {
    KV_WRITE_FUSED.set(on);
}

static SPLIT_ROW: Switch = Switch::on();

/// Whether a view is materialised as a spread row move or a read view where it is one
/// (`views::Strided::row_split`, `row_prefix`). Bit for bit either way: a move is bytes.
pub(crate) fn split_row() -> bool {
    SPLIT_ROW.is_on()
}

/// Turn the row moves of views off (or back on), process-wide: off, a view is repacked element by
/// element, and a prefix copied by whole tiles.
#[doc(hidden)]
pub fn set_split_row(on: bool) {
    SPLIT_ROW.set(on);
}

static DELTA_RULE: Switch = Switch::on();

/// Whether the delta rule is one op ([`crate::delta_rule`]).
#[doc(hidden)]
pub fn delta_rule_one_op() -> bool {
    DELTA_RULE.is_on()
}

/// Turn the one-op delta rule off (or back on), process-wide: off, the model composes it.
#[doc(hidden)]
pub fn set_delta_rule_one_op(on: bool) {
    DELTA_RULE.set(on);
}

static CONV_STATE: Switch = Switch::on();

/// Whether a convolution's state shift is written in place ([`crate::conv_state_shift`]).
#[doc(hidden)]
pub fn conv_one_op() -> bool {
    CONV_STATE.is_on()
}

/// Turn the in-place state shift off (or back on), process-wide: off, the state is the window's row
/// view and a traced step writes it back after the step.
#[doc(hidden)]
pub fn set_conv_one_op(on: bool) {
    CONV_STATE.set(on);
}

static CAUSAL_CONV: Switch = Switch::on();

/// Whether a prompt chunk's short convolution is one op ([`crate::causal_conv`]).
#[doc(hidden)]
pub fn causal_conv_on() -> bool {
    CAUSAL_CONV.is_on()
}

/// Turn the one-op causal convolution off (or back on), process-wide: off, [`crate::causal_conv`]
/// declines and the caller composes it.
#[doc(hidden)]
pub fn set_causal_conv(on: bool) {
    CAUSAL_CONV.set(on);
}

static STATE_IN_PLACE: Switch = Switch::on();

/// Whether a capture with state named up front writes it in place.
pub(crate) fn state_in_place() -> bool {
    STATE_IN_PLACE.is_on()
}

/// Turn writing a capture's state in place off (or back on), process-wide: off, a
/// [`SharedStateTraces`](crate::SharedStateTraces) capture copies its cache and writes it back after
/// the step, as a capture whose state is returned does.
#[doc(hidden)]
pub fn set_state_in_place(on: bool) {
    STATE_IN_PLACE.set(on);
}

#[cfg(test)]
mod softmax_rows_tests {
    use super::SoftmaxRows;

    #[test]
    fn softmax_rows_stored_values_keep_the_env_contract() {
        assert_eq!(SoftmaxRows::Off as u8, 0);
        assert_eq!(SoftmaxRows::On as u8, 1);
        assert_eq!(SoftmaxRows::Auto as u8, 2);
        assert_eq!(SoftmaxRows::from_stored(0), SoftmaxRows::Off);
        assert_eq!(SoftmaxRows::from_stored(1), SoftmaxRows::On);
        assert_eq!(SoftmaxRows::from_stored(2), SoftmaxRows::Auto);
        assert_eq!(SoftmaxRows::from_stored(u8::MAX), SoftmaxRows::Auto);
    }
}
