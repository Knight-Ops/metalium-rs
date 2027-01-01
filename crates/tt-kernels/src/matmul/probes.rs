//! Process-wide probes and negative controls of a product's programs, off by default. The key of every
//! kept program holds them all ([`program_settings`]).

use crate::emit;
use crate::probe::{Probe, Switch};
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::thcon;

/// What of this process's settings and probes a product's programs depend on, whichever op makes
/// them, as one number of 28 bits: [`super::pair_order()`]'s and this module's.
pub(crate) fn program_settings() -> u32 {
    let throttle = PROBE_THROTTLE.get().unwrap_or(0);
    debug_assert!(throttle < 1 << 16, "two bytes: {throttle:#x}");
    let flags = [
        PROBE_THROTTLE_OVERRIDE.on(),
        skip_reload(),
        one_b_column(),
        half_whole_srcb(),
        PROBE_FP32_ROW_STRIDES.on(),
        accumulated_half().is_some(),
        accumulated_half() == Some(1),
    ];
    let flags = flags.iter().fold(0, |bits, &on| bits << 1 | u32::from(on));
    super::pair_order() as u32 | flags << 3 | throttle << 10
}

/// A probe only (`silicon_probe_pair_cost`): each unpacker's `Throttle_mode` in a product's
/// `Src` configuration, unpacker 0 (`B`, into `SrcA`) in the low byte and unpacker 1 (`A`, into
/// `SrcB`) in the next; 0 (the default) is x1, 16 bytes a cycle from L1, and 1 and 2 ask for x2
/// and x4 (`UNPACR_Regular.md`, "Performance").
/// Process-wide.
pub(super) static PROBE_THROTTLE: Probe<u32> = Probe::unset();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_throttle(unpacker0: u32, unpacker1: u32) {
    PROBE_THROTTLE.set(unpacker0 | unpacker1 << 8);
}

/// A probe only (`probe_pair_src_rows`): set unpacker 0's `REG1_ovrd_default_throttle_mode`, which
/// Wormhole's `UNPACR_Regular.md` says Blackhole's unpacker 0 needs for its `Throttle_mode` to count
/// (else x4, x8 for 8-bit data). The bit shares `Config` word 70 with packer 0's own
/// configuration (`THCON_SEC0_REG1`), so the pack role writes it with the rest of that word
/// ([`with_throttle_override`]): an unpack-side write would clear the packer's formats. Unpacker 1's
/// (word 118) ttsim refuses. Process-wide.
static PROBE_THROTTLE_OVERRIDE: Switch = Switch::off();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_throttle_override(on: bool) {
    PROBE_THROTTLE_OVERRIDE.set(on);
}

/// The packer's configuration `pw` with [`PROBE_THROTTLE_OVERRIDE`]'s bit when it is on.
pub(super) fn with_throttle_override(pw: &mut ConfigWords) {
    if PROBE_THROTTLE_OVERRIDE.on() {
        emit::built(pw.set(thcon::THCON_SEC0_REG1_ovrd_default_throttle_mode, 1));
    }
}

/// A probe only (`silicon_probe_performance_contract`, roadmap W1): a continuing K chunk's unpack
/// role skips reloading its priors into `Dst` (the `UnpackToDst` and the `Config` switches either
/// side of it) but keeps the handshake with the math role (`cleared`, then `loaded`), so the
/// protocol is unchanged and only the reload's work leaves. The products are **wrong** (each chunk
/// adds to whatever `Dst` held); only their time means anything: the most packer L1 accumulation
/// (the packer adding each chunk's partial to L1, no reload) could save. Process-wide.
static PROBE_SKIP_RELOAD: Switch = Switch::off();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_skip_reload(on: bool) {
    PROBE_SKIP_RELOAD.set(on);
}

pub(super) fn skip_reload() -> bool {
    PROBE_SKIP_RELOAD.on()
}

/// A probe only: the subblocked block kernel adds each chunk's results to L1 in the packer
/// (`Pack_L1_Acc`) in place of reloading the last chunk's into `Dst`. `Some(half)` is the output half
/// that every chunk adds to: the one a product's last chunk writes. The products are right, but each
/// chunk's sum is rounded on its own, so their bits are not the reload's. Process-wide.
static PROBE_ACCUMULATE: Probe<u32> = Probe::unset();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_accumulate(half: Option<u32>) {
    PROBE_ACCUMULATE.set(half);
}

pub(super) fn accumulated_half() -> Option<usize> {
    PROBE_ACCUMULATE.get().map(|half| half as usize % 2)
}

/// A probe only (`docs/guide/matmul.md`): in the subblocked block kernel
/// every `B` tile of a subblock's `K` step unpacks the subblock's first column, with no base
/// rewrite between them (the wait for the unpacker, the add, the settle, the `WRCFG`, the `NOP`
/// and the stall each further tile takes today). The products are **wrong**; every read stays in
/// the block's own `B` half. Only the time means anything: the most an address counter stepping
/// `B`'s tiles could save. Process-wide.
static PROBE_ONE_B_COLUMN: Switch = Switch::off();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_one_b_column(on: bool) {
    PROBE_ONE_B_COLUMN.set(on);
}

pub(super) fn one_b_column() -> bool {
    PROBE_ONE_B_COLUMN.on()
}

/// A negative control only (`step241::a_half_whole_srcb_unpack_is_another_product`, roadmap W1):
/// an order that holds `A` whole in `SrcB` unpacks only its first face row (512 datums) even where
/// both are live, so `SrcB` rows 32-63 keep whatever they held and the second face row's outputs
/// are **wrong**. It shows a gate's forced order takes the whole `SrcB` unpack. Process-wide.
static PROBE_HALF_WHOLE_SRCB: Switch = Switch::off();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_half_whole_srcb(on: bool) {
    PROBE_HALF_WHOLE_SRCB.set(on);
}

pub(super) fn half_whole_srcb() -> bool {
    PROBE_HALF_WHOLE_SRCB.on()
}

/// A negative control only (`step204::a_bf16_row_relayed_at_fp32_strides_is_another_product`,
/// roadmap W1): a packed row's pairs ([`packed_a_pairs`](super::packed_a_pairs)) step by FP32's 64-byte face rows
/// whatever `A`'s format, so a BF16 row's `K` tile `kk` is unpacked from the wrong place and the product is
/// **wrong**. It shows the gate reads a BF16 row at its own strides. Process-wide.
pub(super) static PROBE_FP32_ROW_STRIDES: Switch = Switch::off();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_fp32_row_strides(on: bool) {
    PROBE_FP32_ROW_STRIDES.set(on);
}
