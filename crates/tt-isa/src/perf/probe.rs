//! The list of accesses that the counter probe (`tt-firmware/src/bin/counter_probe_b.rs`) carries out, and
//! where in L1 it and its results are. Development only: no session loads the image.

/// How many accesses follow.
pub const COUNT: u64 = 0x2_0000;
/// The number (from 1) of the access about to be made, written and fenced before it.
pub const STARTED: u64 = COUNT + 4;
/// The number of the last access that returned, its result written before this.
pub const RETURNED: u64 = COUNT + 8;
/// The number of the first access the image refused; nothing was touched then.
pub const REFUSED: u64 = COUNT + 12;
/// The most accesses in a list.
pub const MAX: u32 = 256;
/// `[kind, address, value, 0]` each.
const ACCESSES: u64 = COUNT + 0x10;
/// One word each.
const RESULTS: u64 = ACCESSES + 16 * MAX as u64;

/// Load `address`. All ones end the run: that is how a word that nothing answers may read.
pub const READ: u32 = 1;
/// As [`READ`], of a word that may hold all ones.
pub const READ_ANY: u32 = 2;
/// Store `value` at `address`.
pub const WRITE: u32 = 3;
/// Let `value` cycles of the wall clock pass; the result is how many did.
pub const WAIT: u32 = 4;
/// Load `address` until it holds `value`, at most [`UNTIL_READS`] times; else the run ends.
pub const UNTIL: u32 = 5;
pub const UNTIL_READS: u32 = 100;

pub const fn access(k: u32) -> u64 {
    ACCESSES + 16 * k as u64
}

pub const fn result(k: u32) -> u64 {
    RESULTS + 4 * k as u64
}

const _: () = assert!(access(MAX) <= result(0));
