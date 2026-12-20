//! Reads and writes a tile's performance counters from RISCV B (`tt_isa::perf::probe`).
//!
//! Nobody is known to have read these words over the NoC, so the first to touch them here is a core of the
//! tile: a load that is never answered then stops B alone. It carries out the accesses the host listed, one at
//! a time. Each one's number is in L1, fenced, before it is made, and its result after, so the host
//! can name the access that never returned while it reads nothing but L1.
//!
//! Every address is checked against `tt_isa::perf`'s lists here as well as on the host. The run ends at the
//! first read of all ones that the list does not expect.

#![no_std]
#![no_main]

use tt_firmware::{fail, finish, l1_read32, l1_write32, publish, spin};
use tt_isa::mailbox::panic_code;
use tt_isa::perf::{self, probe};
use tt_isa::tensix::timestamper::WALL_CLOCK_L;

/// # Safety
///
/// `addr` must be a word [`perf::may_read`] lists.
unsafe fn load(addr: u32) -> u32 {
    // SAFETY: an aligned word of the tile's own registers, per the caller.
    unsafe { core::ptr::read_volatile(addr as *const u32) }
}

/// Publish where the run is, before what follows.
fn stage(at: u64, n: u32) {
    // SAFETY: a fixed aligned word of the probe's L1.
    unsafe { l1_write32(at, n) };
    publish();
}

#[no_mangle]
pub extern "Rust" fn firmware_main() -> ! {
    // The host's list, not a line this core read before.
    publish();
    // SAFETY: the list's aligned header.
    let count = unsafe { l1_read32(probe::COUNT) };
    if count == 0 || count > probe::MAX {
        fail(panic_code::EXPLICIT)
    }
    // The whole list is checked before the first access.
    for k in 0..count {
        let at = probe::access(k);
        // SAFETY: aligned words of access `k`, inside the list.
        let (kind, addr) = unsafe { (l1_read32(at), l1_read32(at + 4)) };
        let allowed = match kind {
            probe::READ | probe::READ_ANY | probe::UNTIL => perf::may_read(u64::from(addr)),
            probe::WRITE => perf::may_write(u64::from(addr)),
            probe::WAIT => true,
            _ => false,
        };
        if !allowed {
            stage(probe::REFUSED, k + 1);
            fail(panic_code::EXPLICIT)
        }
    }
    for k in 0..count {
        let at = probe::access(k);
        // SAFETY: as above.
        let (kind, addr, value) = unsafe { (l1_read32(at), l1_read32(at + 4), l1_read32(at + 8)) };
        stage(probe::STARTED, k + 1);
        // SAFETY: `addr` was checked against the lists, and the wall clock is on them.
        let got = unsafe {
            match kind {
                probe::WRITE => {
                    core::ptr::write_volatile(addr as *mut u32, value);
                    value
                }
                probe::WAIT => {
                    let from = load(WALL_CLOCK_L as u32);
                    loop {
                        let passed = load(WALL_CLOCK_L as u32).wrapping_sub(from);
                        if passed >= value {
                            break passed;
                        }
                    }
                }
                probe::UNTIL => {
                    let mut got = load(addr);
                    for _ in 1..probe::UNTIL_READS {
                        if got == value {
                            break;
                        }
                        got = load(addr);
                    }
                    got
                }
                _ => load(addr),
            }
        };
        // SAFETY: access `k`'s result word.
        unsafe { l1_write32(probe::result(k), got) };
        publish();
        stage(probe::RETURNED, k + 1);
        let gave_up = kind == probe::UNTIL && got != value;
        if gave_up || (kind == probe::READ && got == u32::MAX) {
            break;
        }
    }
    // SAFETY: a fixed aligned word of the probe's L1.
    finish(unsafe { l1_read32(probe::RETURNED) });
    spin()
}
