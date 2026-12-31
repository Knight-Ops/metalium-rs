//! The GDDR KV ring: `slots` contiguous 4 KiB pages on one DRAM channel, so a
//! batch of slots is a single `DramRange` and a staged batch is one coalesced
//! `dram_write` (the proposal's mitigation for per-page PCIe latency).
//!
//! The ring owns slot addresses and the LRU order; the residency policy itself
//! (which blocks are worth keeping) is shared with the host block cache in
//! [`crate::bridge`]. Slots are stable for the ring's life: a block's destination
//! never moves, which is the kernel-side contract.
//!
//! Pages are 4 KiB, 64-byte aligned — what host BAR writes need
//! ([`tt_isa::dram::ALIGN`]). Tile slots (`TILE_SLOT`, 4160 B with the header) are
//! the mover's unit; when a device model consumes the ring through tile ops, the
//! ring moves to slot-strided placement. The host-staged path is page-strided.

use std::collections::{HashMap, HashSet, VecDeque};

use tt_isa::dram::{Dram, DramChannel, DramRange, CHANNEL_BYTES};

use mflashkv::BLOCK_BYTES;

/// Why a slot operation failed.
#[derive(Debug)]
pub enum RingError {
    /// The channel cannot hold the ring at that base.
    NoRoom {
        channel: u8,
        base: u64,
        slots: usize,
    },
    /// No such channel on this chip.
    NoChannel(u8),
    /// No such slot.
    NoSlot(usize),
    /// The block is already resident.
    Resident(u64),
}

impl std::fmt::Display for RingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RingError::NoRoom {
                channel,
                base,
                slots,
            } => write!(
                f,
                "channel {channel} cannot hold {slots} pages at {base:#x}"
            ),
            RingError::NoChannel(c) => write!(f, "no DRAM channel {c} on this chip"),
            RingError::NoSlot(s) => write!(f, "no slot {s}"),
            RingError::Resident(b) => write!(f, "block {b} is already resident"),
        }
    }
}

impl std::error::Error for RingError {}

/// A ring of `slots` 4 KiB KV slots in GDDR, contiguous on one channel.
pub struct KvRing {
    channel: DramChannel,
    base: u64,
    slots: usize,
    free: VecDeque<usize>,
    resident: HashMap<u64, usize>,
    /// Block ids, least recently used first.
    order: VecDeque<u64>,
    dirty: HashSet<u64>,
}

impl KvRing {
    /// Reserve `slots` 4 KiB pages on `channel` at `base` (64 B aligned). The
    /// caller picks a base clear of whatever else lives low in the channel (the
    /// sessions' tensors; the memory bench uses 64 MiB).
    pub fn new(dram: &Dram, channel: u8, slots: usize, base: u64) -> Result<Self, RingError> {
        let ch = dram.channel(channel).ok_or(RingError::NoChannel(channel))?;
        if slots == 0 {
            return Err(RingError::NoRoom {
                channel,
                base,
                slots,
            });
        }
        let end = base + slots as u64 * BLOCK_BYTES as u64;
        if base % tt_isa::dram::ALIGN != 0 || end > CHANNEL_BYTES {
            return Err(RingError::NoRoom {
                channel,
                base,
                slots,
            });
        }
        Ok(Self {
            channel: ch,
            base,
            slots,
            free: (0..slots).collect(),
            resident: HashMap::new(),
            order: VecDeque::new(),
            dirty: HashSet::new(),
        })
    }

    /// How many slots the ring has.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// How many slots are free.
    pub fn free_slots(&self) -> usize {
        self.free.len()
    }

    /// Slot `i`'s 4 KiB range.
    pub fn slot_range(&self, slot: usize) -> Result<DramRange, RingError> {
        if slot >= self.slots {
            return Err(RingError::NoSlot(slot));
        }
        self.channel
            .range(
                self.base + slot as u64 * BLOCK_BYTES as u64,
                BLOCK_BYTES as u64,
            )
            .ok_or(RingError::NoSlot(slot))
    }

    /// The contiguous range covering slots `from..to` (one coalesced write).
    pub fn span_range(&self, from: usize, to: usize) -> Result<DramRange, RingError> {
        if to > self.slots || from >= to {
            return Err(RingError::NoSlot(to.min(self.slots)));
        }
        self.channel
            .range(
                self.base + from as u64 * BLOCK_BYTES as u64,
                (to - from) as u64 * BLOCK_BYTES as u64,
            )
            .ok_or(RingError::NoSlot(to))
    }

    /// The slot holding `block`, if resident.
    pub fn resident(&self, block: u64) -> Option<usize> {
        self.resident.get(&block).copied()
    }

    /// Move `block` to the most-recently-used end.
    pub fn touch(&mut self, block: u64) {
        if self.resident.contains_key(&block) {
            self.order.retain(|&b| b != block);
            self.order.push_back(block);
        }
    }

    /// A free slot, if any.
    pub fn free_slot(&mut self) -> Option<usize> {
        self.free.pop_front()
    }

    /// Evict the least recently used resident block, returning it, its slot, and
    /// whether it was dirty (the caller writes it back before reusing the slot).
    pub fn evict_lru(&mut self) -> Option<(u64, usize, bool)> {
        let victim = self.order.pop_front()?;
        let slot = self.resident.remove(&victim)?;
        let was_dirty = self.dirty.remove(&victim);
        Some((victim, slot, was_dirty))
    }

    /// Assign `block` to `slot`.
    pub fn assign(&mut self, block: u64, slot: usize) -> Result<(), RingError> {
        if self.resident.contains_key(&block) {
            return Err(RingError::Resident(block));
        }
        if slot >= self.slots {
            return Err(RingError::NoSlot(slot));
        }
        self.free.retain(|&s| s != slot);
        self.resident.insert(block, slot);
        self.order.push_back(block);
        Ok(())
    }

    /// Give a slot back to the free list without a block on it.
    pub fn release_slot(&mut self, slot: usize) {
        if slot < self.slots && !self.free.contains(&slot) {
            self.free.push_back(slot);
        }
    }

    /// Mark `block` dirty: the card rewrote it, so eviction must write it back.
    pub fn mark_dirty(&mut self, block: u64) {
        if self.resident.contains_key(&block) {
            self.dirty.insert(block);
        }
    }

    /// Whether `block` is dirty.
    pub fn is_dirty(&self, block: u64) -> bool {
        self.dirty.contains(&block)
    }

    /// Mark `block` clean (a staged-from-NVMe block starts clean).
    pub fn mark_clean(&mut self, block: u64) {
        self.dirty.remove(&block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(slots: usize) -> KvRing {
        KvRing::new(&Dram::FULL, 0, slots, 64 << 20).unwrap()
    }

    #[test]
    fn slots_are_contiguous_and_stable() {
        let r = ring(8);
        let a = r.slot_range(0).unwrap();
        let b = r.slot_range(7).unwrap();
        assert_eq!(a.len(), BLOCK_BYTES as u64);
        assert_eq!(b.offset(), a.offset() + 7 * BLOCK_BYTES as u64);
        let span = r.span_range(2, 5).unwrap();
        assert_eq!(span.offset(), a.offset() + 2 * BLOCK_BYTES as u64);
        assert_eq!(span.len(), 3 * BLOCK_BYTES as u64);
        assert!(r.slot_range(8).is_err());
        assert!(
            KvRing::new(&Dram::FULL, 0, 8, 63).is_err(),
            "unaligned base refused"
        );
    }

    #[test]
    fn claim_and_evict_follow_lru_order() {
        let mut r = ring(2);
        let s0 = r.free_slot().unwrap();
        r.assign(10, s0).unwrap();
        let s1 = r.free_slot().unwrap();
        r.assign(11, s1).unwrap();
        assert_eq!(r.free_slots(), 0);
        assert_eq!(r.resident(10), Some(s0));
        r.touch(10); // 11 is now the LRU victim
        let (victim, slot, was_dirty) = r.evict_lru().unwrap();
        assert_eq!(victim, 11);
        assert_eq!(slot, s1);
        assert!(!was_dirty);
        assert_eq!(r.resident(11), None);
        r.assign(12, slot).unwrap();
        assert_eq!(r.resident(12), Some(s1));
        assert!(r.assign(10, s0).is_err(), "already resident");
    }

    #[test]
    fn dirty_tracking_is_per_block() {
        let mut r = ring(2);
        let s = r.free_slot().unwrap();
        r.assign(5, s).unwrap();
        assert!(!r.is_dirty(5));
        r.mark_dirty(5);
        assert!(r.is_dirty(5));
        r.mark_clean(5);
        assert!(!r.is_dirty(5));
    }
}
