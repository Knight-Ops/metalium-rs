//! Waits: a thread's instructions held back until a unit is done.

use bitflags::bitflags;

use crate::isa::generated::typed;
use crate::isa::{Bits, Instruction};

bitflags! {
    /// Which of this thread's *following* instructions a wait must hold back: the
    /// units that consume what the waited-on unit produces.
    ///
    /// `STALLWAIT`'s block mask does not name what to wait *for* -- the condition mask
    /// does that -- it names which later instructions stall until the condition
    /// clears (`STALLWAIT.md`, "Block mask"). Everything else runs past it. So a wait
    /// for unpacker 0 that blocks only B3 (the unpackers) holds back the next
    /// `UNPACR` and lets the `SFPLOAD`s that read what it wrote go ahead. The first
    /// silicon run of the elementwise gate did exactly that and read `Dst` before the
    /// unpacker had written it; ttsim evaluates each unit synchronously and cannot
    /// show the race. Every wait helper therefore takes the consumer as an argument
    /// it cannot omit, and blocks the producer's own unit in addition.
    ///
    /// The bits are `STALLWAIT`'s and `SEMWAIT`'s block mask, B0..B8. Blackhole renumbers them
    /// relative to Wormhole; these are Blackhole's.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(transparent)]
    pub struct Before: u32 {
        /// B0 — Miscellaneous Unit, Mover, Scalar Unit, Packer *and* Unpacker.
        const ANY_DMA = 1 << 0;
        /// B1 — Sync Unit.
        const SYNC = 1 << 1;
        /// B2 — Packer.
        const PACKER = 1 << 2;
        /// B3 — Unpackers.
        const UNPACKER = 1 << 3;
        /// B4 — Mover.
        const MOVER = 1 << 4;
        /// B5 — Scalar Unit (ThCon).
        const SCALAR = 1 << 5;
        /// B6 — Matrix Unit (FPU).
        const MATRIX = 1 << 6;
        /// B7 — Configuration Unit.
        const CONFIG = 1 << 7;
        /// B8 — Vector Unit (SFPU).
        const SFPU = 1 << 8;
        /// Every unit: a full barrier on this thread. What the end of a program, or
        /// anything a RISC-V core or the host will read afterwards, wants.
        const EVERYTHING = (1 << 9) - 1;
    }
}

impl Before {
    /// The block-mask operand that names them.
    pub(crate) const fn operand(self) -> Bits<9> {
        Bits::low(self.bits())
    }
}

bitflags! {
    /// What a wait waits for: `STALLWAIT`'s condition mask, C0..C12 (`STALLWAIT.md`, "Condition
    /// mask"), in Blackhole's numbering.
    ///
    /// Each reads "keep on waiting if…", so a set bit is a reason to stall.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(transparent)]
    pub struct Until: u32 {
        /// C0 — the Scalar Unit has memory requests outstanding for this thread.
        const SCALAR_OUTSTANDING = 1 << 0;
        /// C1 — this thread has an instruction anywhere in unpacker 0's pipeline.
        const UNPACKER0_BUSY = 1 << 1;
        /// C2 — this thread has an instruction anywhere in unpacker 1's pipeline.
        const UNPACKER1_BUSY = 1 << 2;
        /// C3 — this thread has an instruction anywhere in the packer pipeline.
        const PACKER_BUSY = 1 << 3;
        /// C4 — this thread has an instruction anywhere in the Matrix Unit pipeline.
        const MATRIX_BUSY = 1 << 4;
        /// C5 — `SrcA[Unpackers[0].SrcBank].AllowedClient != Unpackers`.
        const SRCA_NOT_UNPACKER = 1 << 5;
        /// C6 — `SrcB[Unpackers[1].SrcBank].AllowedClient != Unpackers`.
        const SRCB_NOT_UNPACKER = 1 << 6;
        /// C7 — `SrcA[MatrixUnit.SrcABank].AllowedClient != MatrixUnit`.
        const SRCA_NOT_MATRIX = 1 << 7;
        /// C8 — `SrcB[MatrixUnit.SrcBBank].AllowedClient != MatrixUnit`.
        const SRCB_NOT_MATRIX = 1 << 8;
        /// C9 — the Mover has memory requests outstanding, from any thread.
        const MOVER_OUTSTANDING = 1 << 9;
        /// C10 — this thread's RISC-V core has a request against GPRs, configuration
        /// or TDMA-RISC that has been emitted but not processed.
        const RISCV_REQUEST_PENDING = 1 << 10;
        /// C11 — this thread has an instruction anywhere in the SFPU pipeline.
        const SFPU_BUSY = 1 << 11;
        /// C12 — *any* thread has an instruction in the Configuration Unit pipeline.
        const CONFIG_BUSY = 1 << 12;
    }
}

/// `STALLWAIT` with an arbitrary pair of masks.
///
/// Prefer the paired helpers below. The specification's own notes on the condition
/// mask say which block bit each condition needs, and a condition set without its
/// block bit waits without stopping anything from running past it — which looks
/// like a race rather than a missing bit.
///
/// The two masks are types of their own, so one cannot stand where the other belongs:
///
/// ```
/// use tt_isa::backend::{stallwait, Before, Until};
/// let _ = stallwait(Before::PACKER, Until::PACKER_BUSY);
/// ```
/// ```compile_fail,E0308
/// use tt_isa::backend::{stallwait, Before, Until};
/// let _ = stallwait(Until::PACKER_BUSY, Before::PACKER);
/// ```
pub const fn stallwait(before: Before, until: Until) -> Instruction {
    typed::stallwait(before.operand(), Bits::low(until.bits()))
}

/// Hold back `before`, and the Configuration Unit (B7), until no thread has an instruction in the
/// Configuration Unit's pipeline (C12): what this thread wrote to `Config` has landed.
pub const fn wait_for_config(before: Before) -> Instruction {
    stallwait(before.union(Before::CONFIG), Until::CONFIG_BUSY)
}

/// Drain this thread's scalar memory requests (Blackhole C0), blocking scalar
/// issue and the selected consumers. This does not drain another thread.
pub const fn wait_for_scalar(before: Before) -> Instruction {
    stallwait(before.union(Before::SCALAR), Until::SCALAR_OUTSTANDING)
}

/// Drain the shared hardware mover (Blackhole C9), blocking mover issue and
/// selected consumers. The caller must own mover configuration until completion.
pub const fn wait_for_mover(before: Before) -> Instruction {
    stallwait(before.union(Before::MOVER), Until::MOVER_OUTSTANDING)
}

/// Wait until this thread has drained unpacker 0 (C1), holding back its own
/// unit (B3) and `before`.
pub const fn wait_for_unpacker0(before: Before) -> Instruction {
    stallwait(before.union(Before::UNPACKER), Until::UNPACKER0_BUSY)
}

/// Wait until this thread has drained unpacker 1 (C2), holding back B3 and
/// `before`.
pub const fn wait_for_unpacker1(before: Before) -> Instruction {
    stallwait(before.union(Before::UNPACKER), Until::UNPACKER1_BUSY)
}

/// Wait until this thread has drained the packer (C3), holding back B2 and
/// `before`.
pub const fn wait_for_packer(before: Before) -> Instruction {
    stallwait(before.union(Before::PACKER), Until::PACKER_BUSY)
}

/// Wait until this thread has drained the SFPU (C11), holding back B8 and
/// `before`.
pub const fn wait_for_sfpu(before: Before) -> Instruction {
    stallwait(before.union(Before::SFPU), Until::SFPU_BUSY)
}

/// Wait until this thread has drained the Matrix Unit (C4), holding back B6 and
/// `before`.
///
/// `ZEROACC` runs on the Matrix Unit, not on the SFPU — easy to get wrong, since
/// everything around it in a `Dst` scrub is SFPU work.
pub const fn wait_for_matrix(before: Before) -> Instruction {
    stallwait(before.union(Before::MATRIX), Until::MATRIX_BUSY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::generated::defs;

    /// Each helper waits on its own condition, always holds back its own unit --
    /// a condition without its block bit waits without stopping anything -- and
    /// also holds back the consumers it is given.
    #[test]
    fn the_stall_helpers_block_their_own_unit_and_the_named_consumers() {
        for (insn, before, until) in [
            (
                wait_for_unpacker0(Before::SFPU),
                Before::UNPACKER | Before::SFPU,
                Until::UNPACKER0_BUSY,
            ),
            (
                wait_for_packer(Before::EVERYTHING),
                Before::EVERYTHING,
                Until::PACKER_BUSY,
            ),
            (
                wait_for_sfpu(Before::PACKER),
                Before::SFPU | Before::PACKER,
                Until::SFPU_BUSY,
            ),
            (
                wait_for_matrix(Before::MATRIX),
                Before::MATRIX,
                Until::MATRIX_BUSY,
            ),
        ] {
            assert_eq!(insn.def().key(), "STALLWAIT_BH");
            assert_eq!(insn.operand("BlockMask"), Some(before.bits()));
            assert_eq!(insn.operand("ConditionMask"), Some(until.bits()));
        }
    }

    /// The case that broke the elementwise gate on silicon: an unpack into `Dst`
    /// followed by SFPU reads of it. The wait must hold the SFPU, not only the
    /// unpackers.
    #[test]
    fn an_unpack_consumed_by_the_sfpu_holds_the_sfpu() {
        let insn = wait_for_unpacker0(Before::SFPU);
        let mask = insn.operand("BlockMask").unwrap();
        assert_ne!(
            mask & Before::SFPU.bits(),
            0,
            "the SFPU would run past the wait"
        );
    }

    /// Blackhole renumbers the condition mask relative to Wormhole, so these
    /// constants are the Blackhole ones and must not be reused for the superseded
    /// encoding.
    #[test]
    fn the_stall_masks_are_blackholes() {
        assert_eq!(
            defs::STALLWAIT.page(),
            "TensixTile/TensixCoprocessor/STALLWAIT.md"
        );
        assert!(defs::STALLWAIT.provenance().is_documented_for_blackhole());
        // Nine block bits and thirteen condition bits, per the page's own tables.
        assert_eq!(defs::STALLWAIT.field("BlockMask").unwrap().width(), 9);
        assert_eq!(defs::STALLWAIT.field("ConditionMask").unwrap().width(), 13);
        assert_eq!(Before::all().bits(), 0x1ff);
        assert_eq!(Before::all(), Before::EVERYTHING);
        assert_eq!(Before::SFPU.bits(), 1 << 8, "B8 is the highest block bit");
        assert_eq!(Until::all().bits(), 0x1fff);
        assert_eq!(
            Until::CONFIG_BUSY.bits(),
            1 << 12,
            "C12 is the highest condition bit"
        );
    }
}
