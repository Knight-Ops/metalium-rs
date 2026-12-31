//! The encoders of `tt_isa` for the kernel builders of this crate.
//!
//! An encoder refuses an operand that does not fit its field. A builder's operands are its own: constants,
//! rows of `Dst`, slots its L1 plan placed. One that does not fit is a mistake in the builder and not in
//! what it was asked for, so these return the instruction, and [`built`] is where such a mistake stops.
//! What a caller can get wrong is checked before anything is encoded.

use tt_isa::backend::{self, block, cond, Before, ThreadConfigEntry};
use tt_isa::cfg::{ConfigField, ThreadConfigField};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;

/// What an encoder made of a builder's own operands.
#[track_caller]
pub(crate) fn built<T, E: std::fmt::Debug>(made: Result<T, E>) -> T {
    made.expect("a builder's operands fit the instruction it encodes")
}

/// The `SETC16` of one `ThreadConfig` entry: `values` in its fields, the rest of it zero.
#[track_caller]
pub(crate) fn thread_entry(values: &[(ThreadConfigField, u16)]) -> Instruction {
    let entry = ThreadConfigEntry::zeroed(values[0].0.addr32());
    let set = |entry: ThreadConfigEntry, &(field, value): &_| built(entry.set(field, value));
    built(values.iter().fold(entry, set).encode())
}

/// Hold `units` (`backend::block`) until this thread's `Config` writes have landed.
pub(crate) fn config_landed(units: u32) -> Instruction {
    built(backend::stallwait(units | block::CONFIG, cond::CONFIG_BUSY))
}

/// All 32 bits of GPR `gpr`.
#[track_caller]
pub(crate) fn set_gpr(gpr: u32, value: u32) -> [Instruction; 2] {
    built(backend::set_gpr(gpr, value))
}

/// GPR `sum` as the sum of two, modulo 2^32.
#[track_caller]
pub(crate) fn add_gprs(sum: u32, right: u32, left: u32) -> Instruction {
    built(encode::adddmareg(sum, right, left))
}

/// The `Config` word that holds `field`, whole, from GPR `gpr`.
#[track_caller]
pub(crate) fn config_from_gpr(field: ConfigField, gpr: u32) -> Instruction {
    built(backend::write_word(gpr, field.addr32()))
}

macro_rules! waits {
    ($($(#[$doc:meta])* $wait:ident)*) => {$(
        $(#[$doc])*
        pub(crate) fn $wait(before: Before) -> Instruction {
            built(backend::$wait(before))
        }
    )*};
}

waits! {
    /// Hold `before` until unpacker 0 is done.
    wait_for_unpacker0
    /// Hold `before` until unpacker 1 is done.
    wait_for_unpacker1
    /// Hold `before` until the packer is done.
    wait_for_packer
    /// Hold `before` until the Vector Unit is done.
    wait_for_sfpu
    /// Hold `before` until the Matrix Unit is done.
    wait_for_matrix
}
