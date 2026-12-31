//! [`super::PROBE_GATHER`]'s word.

use bitflags::bitflags;

/// The word's high half when it means anything: a stale word does not.
const MAGIC: u32 = 0x9A7E_0000;

bitflags! {
    /// What a gather's tile reads skip under the probe.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(transparent)]
    pub struct Skip: u32 {
        /// Build each tile's request without [`super::ReadPlan::read`]'s checks.
        const CHECKS = 1;
        /// Make each tile's request but do not issue it.
        const ISSUE = 2;
        /// Make no request at all: the record's expansion and the sink's call alone.
        const REQUEST = 4;
    }
}

const _: () = assert!(Skip::all().bits() & MAGIC == 0);

impl Skip {
    /// The word that asks for these.
    pub const fn word(self) -> u32 {
        MAGIC | self.bits()
    }

    /// What `word` asks for: nothing unless it is one of [`Self::word`]'s. A bit without a name is
    /// passed over: alone, it leaves the reads as built.
    pub const fn from_word(word: u32) -> Self {
        if word & 0xFFFF_0000 == MAGIC {
            Self::from_bits_retain(word & Self::all().bits())
        } else {
            Self::empty()
        }
    }
}
