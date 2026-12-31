//! The encoders of `tt_isa` for the kernel builders of this crate.
//!
//! Most operands are of a type that fits its field (`tt_isa::isa::Bits`, a GPR, an `LReg`), and constants are
//! checked by the compiler (`tt_isa::constant!`), so their encoders have nothing to refuse. What is left are
//! operands a builder works out: rows of `Dst`, addresses of the slots its L1 plan placed. One that does not
//! fit is a mistake in the builder and not in what it was asked for, and [`built`] is where it stops. What a
//! caller can get wrong is checked before anything is encoded.

pub(crate) use tt_isa::backend::{
    add_gprs, set_gpr, wait_for_config, wait_for_matrix, wait_for_packer, wait_for_sfpu,
    wait_for_unpacker0, wait_for_unpacker1, write_word,
};

use tt_isa::backend;
use tt_isa::cfg::ThreadConfigField;
use tt_isa::isa::{Bits, Instruction};

/// What an encoder made of a builder's own operands.
#[track_caller]
pub(crate) fn built<T, E: std::fmt::Debug>(made: Result<T, E>) -> T {
    made.expect("a builder's operands fit the instruction it encodes")
}

/// The `SETC16` of one `ThreadConfig` entry: `values` in its fields, the rest of it zero.
#[track_caller]
pub(crate) fn thread_entry(values: &[(ThreadConfigField, u16)]) -> Instruction {
    built(backend::thread_entry(values))
}

/// Row `row` of `Dst`, or of its 16-bit halves.
#[track_caller]
pub(crate) fn dst_row(row: u32) -> Bits<10> {
    Bits::new(row).expect("`Dst` has 1024 rows")
}

/// Row `row` of a bank of `SrcA` or `SrcB`.
#[track_caller]
pub(crate) fn src_row(row: u32) -> Bits<6> {
    Bits::new(row).expect("a bank of `Src` has 64 rows")
}
