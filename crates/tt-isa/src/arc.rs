//! The ARC tile and its telemetry table: how to ask the chip what it *is*.
//!
//! Everything else in this crate describes hardware that behaves the same on
//! every Blackhole. This module exists because two things do not: which Tensix
//! columns were fused off for yield, and whether the NoC translates coordinates.
//! Both vary per ASIC, and both must be known *before* the first access to a
//! Tensix tile, because getting either wrong is not a failed read.
//!
//! A NoC read to a fused-off tile never returns. The tile's NIU is powered down,
//! so nothing answers, the host's MMIO read through a TLB window never completes,
//! and the chip is left with a hung NoC. The driver's recovery for that is an
//! ASIC + M3 reset (`blackhole.c:608-613`, `reset_arg = 3`), and the ARC's own
//! watchdog reaches the same place after `auto_reset_timeout` seconds
//! (`blackhole.c:704`). Either way the PCIe link drops. On a host that has the
//! card passed through to a VM, that link-down takes the host with it.
//!
//! So this is not an optimisation or a nicety. It is the only safe order of
//! operations: ask the ARC, then address Tensix.
//!
//! The constants are taken from the loaded driver rather than the ISA
//! specification, which does not document the telemetry table. They are quoted
//! from `/usr/src/tenstorrent-2.11.0` — the DKMS source for the `tenstorrent`
//! module this host binds — with tag numbers from UMD's `TelemetryTag`
//! (`umd/device/types/telemetry.hpp`), the only published enumeration of them.

use crate::noc::{Noc0, NocCoord};

/// The ARC tile's coordinate.
///
/// `blackhole.c:59-60` (`ARC_X 8`, `ARC_Y 0`). Unusually for this crate, the
/// value is safe to use without first knowing whether coordinate translation is
/// enabled: `NoC/Coordinates.md` gives rows `Y = 0` and `Y = 1` as the two
/// rows where "X translation not applied", so `(8, 0)` denotes the same tile in
/// raw and translated space alike.
///
/// That invariance is what makes the whole bootstrap possible. Reading the
/// harvesting mask requires addressing a tile, and every *other* coordinate's
/// meaning depends on the translation state we are trying to read.
pub const ARC_X: u8 = 8;
/// See [`ARC_X`].
pub const ARC_Y: u8 = 0;

/// The ARC tile on NoC #0.
pub fn arc_tile() -> NocCoord<Noc0> {
    // Both axes are in range by construction, so the Option cannot be None.
    NocCoord::new(ARC_X, ARC_Y).expect("the ARC coordinate is within the grid")
}

/// Reset-unit scratch register `n` (`blackhole.c:61`).
pub const fn reset_scratch(n: u32) -> u64 {
    0x8003_0400 + (n as u64) * 4
}

/// Points at the telemetry table header (`blackhole.c:62`, `RESET_SCRATCH(13)`).
pub const TELEMETRY_PTR: u64 = reset_scratch(13);
/// Points at the telemetry data block (`blackhole.c:63`, `RESET_SCRATCH(12)`).
pub const TELEMETRY_DATA: u64 = reset_scratch(12);

/// Base of the ARC's CSM, the only address range the telemetry table may live in
/// (`telemetry.h:82`).
pub const CSM_BASE: u64 = 0x1000_0000;
/// Size of the ARC's CSM (`telemetry.h:83`).
pub const CSM_SIZE: u64 = 1 << 19;

/// Does `[addr, addr + len)` lie within the ARC's CSM?
///
/// The driver bounds-checks every telemetry address this way (`telemetry.h:89-92`)
/// before issuing the read, and so must we: the pointers come from firmware, and
/// a CSM read is a NoC read. An address outside the CSM is not merely wrong, it
/// is a read to an unmapped ARC address, which is the hang this module exists to
/// avoid.
pub const fn is_within_csm(addr: u64, len: u64) -> bool {
    addr >= CSM_BASE && addr <= (CSM_BASE + CSM_SIZE).saturating_sub(len)
}

/// The ARC firmware's message queues: how software asks the ARC to change the
/// chip's operating point, among other things.
///
/// Not in the ISA documentation; transcribed from UMD, which is how tt-metal
/// talks to it (`umd/device/arc/blackhole_arc_message_queue.cpp`,
/// `blackhole_implementation.hpp`, `types/blackhole_arc.hpp`). The one message
/// this crate needs is [`msg::AICLK_GO_BUSY`], which UMD sends whenever it brings
/// a chip up: without it the chip stays at its idle operating point, where the
/// Matrix Unit's reads of `SrcA`/`SrcB` are not reliable -- see
/// `docs/learnings/ttsim-divergence.md` row 48.
pub mod queue {
    /// Holds the CSM address of the queue control block (`SCRATCH_RAM_11`).
    pub const CONTROL_PTR: u64 = super::reset_scratch(11);
    /// Writing [`FW_INT_VAL`] here tells the ARC a request is waiting.
    pub const FW_INT: u64 = 0x8003_0100;
    pub const FW_INT_VAL: u32 = 1 << 16;
    /// Words in each queue's header: request write pointer at 0, response read
    /// pointer at 1, request read pointer at 4, response write pointer at 5.
    pub const HEADER_WORDS: u64 = 8;
    /// Words in one request or response entry: the message code (or status),
    /// then up to seven arguments (or return values).
    pub const ENTRY_WORDS: u64 = 8;
    pub const REQUEST_WPTR: u64 = 0;
    pub const RESPONSE_RPTR: u64 = 1;
    pub const REQUEST_RPTR: u64 = 4;
    pub const RESPONSE_WPTR: u64 = 5;
    /// Which queue application software uses (`BlackholeArcMessageQueueIndex`).
    pub const APPLICATION: u64 = 3;
    /// A response status below this is success.
    pub const RESPONSE_OK_LIMIT: u32 = 240;
}

/// ARC message codes (`types/blackhole_arc.hpp`, `ArcMessageType`).
///
/// Numbers, not an enum: the firmware's list is longer and grows without this crate, and a code goes
/// from here into one argument that takes nothing else (`Device::arc_message`).
pub mod msg {
    /// Raise AICLK (and the voltage with it) to the busy operating point.
    pub const AICLK_GO_BUSY: u32 = 0x52;
    /// Return to the idle operating point.
    pub const AICLK_GO_LONG_IDLE: u32 = 0x54;
}

/// Upper bound on telemetry table entries (`telemetry.h:87`).
pub const TELEMETRY_MAX_ENTRIES: u32 = 1 << 16;

/// Highest telemetry major version this code understands.
///
/// The driver refuses anything above 1 (`blackhole.c:494-497`) rather than
/// guessing at a layout it does not know, and the same reasoning applies here.
pub const TELEMETRY_MAX_MAJOR_VERSION: u32 = 1;

/// Telemetry tag numbers, from UMD's `TelemetryTag`
/// (`umd/device/types/telemetry.hpp:11-75`).
///
/// Only the tags this workspace reads are listed. The driver's own enumeration
/// (`telemetry.h:20-46`) is a strict subset of UMD's and omits every tag here
/// except [`tag::TIMER_HEARTBEAT`], which is why the driver's sysfs cannot answer the
/// harvesting question: `tt_telemetry_probe` builds its address cache only for
/// tags backing a sysfs or hwmon attribute (`telemetry.c:42-77`), so a lookup of
/// any other tag returns `TELEM_ADDR_INVALID`.
///
/// Numbers, not a type: the directory is the firmware's, which publishes tags that no name here has,
/// and a dump of it reads each back by its number. A reader takes one tag and no other number.
pub mod tag {
    /// Core voltage in mV (UMD `TelemetryTag::VCORE`).
    pub const VCORE: u16 = 6;
    /// AI clock in MHz (UMD `TelemetryTag::AICLK`).
    pub const AICLK: u16 = 14;
    /// Firmware versions (UMD Blackhole `TelemetryTag`; tt-metal
    /// `tools/triage/firmware_versions.py` reads the same five): the Ethernet
    /// base firmware, the DM application firmware, the flash bundle, and CM
    /// firmware. tt-metal's two-ERISC mode needs Ethernet firmware >= 1.7.0
    /// (`tt_metal/llrt/firmware_capability.cpp:29`).
    pub const ETH_FW_VERSION: u16 = 24;
    pub const DM_APP_FW_VERSION: u16 = 26;
    pub const FLASH_BUNDLE_VERSION: u16 = 28;
    pub const CM_FW_VERSION: u16 = 29;
    /// Bitmask of *enabled* Tensix columns.
    ///
    /// Enabled rather than harvested, so a firmware that does not publish the tag
    /// cannot be mistaken for a chip with nothing fused off — the absent tag and
    /// the all-harvested mask are both zero, and zero enabled columns is
    /// self-evidently not a usable chip.
    pub const ENABLED_TENSIX_COL: u16 = 34;
    /// Bitmask of *enabled* Ethernet tiles, bit `i` for endpoint `Ei`.
    ///
    /// `MEASURED`, not from UMD: `0x3edf` on both p150a cards, and its two clear
    /// bits are exactly the tiles whose `NIU_CFG_0` says harvested
    /// (`silicon_eth_survey`). See [`crate::eth::Ethernet`].
    pub const ENABLED_ETH: u16 = 35;
    /// Nonzero when the NoC translates coordinates.
    pub const NOC_TRANSLATION: u16 = 40;
    /// Per-channel GDDR training and BIST state. See [`crate::dram::Training`]
    /// for the layout; `MEASURED` `0x5555_5555` on both cards.
    pub const GDDR_STATUS: u16 = 22;
    /// GDDR data rate in MT/s (`WormholeB0/ARCTile/Telemetry.md:54`).
    /// `MEASURED` `0x3e80` = 16000 on both cards.
    pub const GDDR_SPEED: u16 = 23;
    /// Bitmask of *enabled* DRAM channels, bit `c` for channel `c` (UMD
    /// `blackhole_tt_device.cpp:155-157` reads its complement as the harvesting
    /// mask). `MEASURED` `0xff` on both cards, as a p150 should be.
    pub const ENABLED_GDDR: u16 = 36;
    /// Packed harvesting state. **Published and empty — do not use.**
    ///
    /// Measured `0x00000000` on both p150a cards here (firmware bundle 19.14.0.0),
    /// each of which has two Tensix columns fused off. The tag appears in the
    /// directory, so it is not absent, it just carries nothing; read as a source
    /// or even as a cross-check it reports an unharvested chip and sends you back
    /// into a 140-tile sweep. Kept named so a reader who finds it in UMD's tag list
    /// learns that here rather than by crashing a host, and so the probe can keep
    /// printing it in case a later firmware fills it in.
    pub const HARVESTING_STATE: u16 = 4;
    /// Firmware heartbeat counter; changes while the ARC is alive
    /// (tt-kmd's own `sysfs-attributes.md`, line 68).
    pub const TIMER_HEARTBEAT: u16 = 32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_registers_match_the_driver() {
        // blackhole.c:61-63.
        assert_eq!(reset_scratch(0), 0x8003_0400);
        assert_eq!(TELEMETRY_DATA, 0x8003_0430);
        assert_eq!(TELEMETRY_PTR, 0x8003_0434);
    }

    #[test]
    fn csm_bounds_reject_what_the_driver_rejects() {
        assert!(is_within_csm(CSM_BASE, 4));
        assert!(is_within_csm(CSM_BASE + CSM_SIZE - 4, 4));
        // One byte past the end, and the classic off-by-four.
        assert!(!is_within_csm(CSM_BASE + CSM_SIZE, 4));
        assert!(!is_within_csm(CSM_BASE + CSM_SIZE - 3, 4));
        assert!(!is_within_csm(CSM_BASE - 4, 4));
        // A zero pointer is the shape an absent telemetry table takes.
        assert!(!is_within_csm(0, 4));
    }

    #[test]
    fn the_arc_coordinate_is_translation_invariant() {
        // NoC/Coordinates.md: X translation is not applied when Y is 0 or 1,
        // so this coordinate means the same thing whether or not translation is on.
        // If this ever changes, the bootstrap in `tt_device::telemetry` loses the
        // one tile it can address before it knows the translation state.
        assert_eq!(ARC_Y, 0);
        let arc = arc_tile();
        assert_eq!((arc.x(), arc.y()), (ARC_X, ARC_Y));
    }
}
