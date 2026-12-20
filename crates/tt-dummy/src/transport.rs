//! The dummy card: a [`Transport`] that executes nothing and answers the host's protocol words as
//! the firmware would.
//!
//! What it keeps: every tile's L1 and registers the host writes (sparse, in pages), so a word the
//! host reads back is the word it wrote; and the ARC's telemetry and message queue, from the
//! fixture. What it drops: GDDR, which reads as zeros, and so every tensor's values. What it
//! answers: the words firmware would write in reply to the host's (the rules below, each named in
//! [`crate::rules`]). A word the host polls that no rule answers fails loudly, naming the word,
//! after [`POLL_LIMIT`] reads of it with no write in between: the silicon path's own polls would
//! otherwise wait out a deadline and fail less clearly.
//!
//! It reports `is_simulated() == false`, as a card does: the host takes the silicon path
//! exactly, grid, push window, matmul configuration, block cache and all.

use std::collections::HashMap;

use tt_device::tlb::{self, WindowKind};
use tt_device::{Bar, ConfigOffset, HostMemory, Transport, TransportError};
use tt_isa::noc::ChipId;

use crate::fixture::Card;
use crate::rules::{self, Effects};

/// Reads of one word, with no write between, after which a poll is declared unanswered.
pub const POLL_LIMIT: u32 = 200_000;

/// Where the dummy's host memory says it sits on the card's NoC (any PCIe address does: the
/// card never reaches it).
pub const HOST_NOC_BASE: u64 = 0x1000_0000_0000_0000 + 0x1_0000_0000;

const PAGE: u64 = 4096;

/// A tile's memory: pages written so far; everything else reads zero.
#[derive(Default)]
pub(crate) struct Sparse {
    pages: HashMap<u64, Box<[u8; PAGE as usize]>>,
}

impl Sparse {
    pub(crate) fn read(&self, addr: u64, dst: &mut [u8]) {
        let mut done = 0usize;
        while done < dst.len() {
            let at = addr + done as u64;
            let (page, off) = (at / PAGE, (at % PAGE) as usize);
            let n = (PAGE as usize - off).min(dst.len() - done);
            match self.pages.get(&page) {
                Some(p) => dst[done..done + n].copy_from_slice(&p[off..off + n]),
                None => dst[done..done + n].fill(0),
            }
            done += n;
        }
    }

    pub(crate) fn write(&mut self, addr: u64, src: &[u8]) {
        let mut done = 0usize;
        while done < src.len() {
            let at = addr + done as u64;
            let (page, off) = (at / PAGE, (at % PAGE) as usize);
            let n = (PAGE as usize - off).min(src.len() - done);
            let p = self
                .pages
                .entry(page)
                .or_insert_with(|| Box::new([0; PAGE as usize]));
            p[off..off + n].copy_from_slice(&src[done..done + n]);
            done += n;
        }
    }

    pub(crate) fn r32(&self, addr: u64) -> u32 {
        let mut b = [0u8; 4];
        self.read(addr, &mut b);
        u32::from_le_bytes(b)
    }

    pub(crate) fn w32(&mut self, addr: u64, v: u32) {
        self.write(addr, &v.to_le_bytes());
    }

    fn bytes(&self) -> usize {
        self.pages.len() * PAGE as usize
    }
}

/// Is `(x, y)` a GDDR endpoint (translated: X 17 and 18, Y 12..24, `DramChannel::endpoint`)?
pub fn is_gddr(x: u8, y: u8) -> bool {
    (x == 17 || x == 18) && (12..24).contains(&y)
}

/// What the dummy has seen: for a report, and for a gate that wants to know nothing was missed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Bytes the host wrote to GDDR (dropped) and read from it (zeros).
    pub gddr_written: u64,
    pub gddr_read: u64,
    /// Lists the host queued on any mover (`QUEUE_HEAD` writes) and descriptors it started
    /// (`SEQ` writes).
    pub lists: u64,
    pub descriptors: u64,
    /// ARC messages answered.
    pub arc_messages: u64,
    /// Role generations acknowledged.
    pub generations: u64,
    /// `CREDIT` entries of finished lists applied.
    pub credits: u64,
}

/// One dummy card.
pub struct DummyTransport {
    card: Card,
    cables: Vec<crate::fixture::Cable>,
    wires: rules::eth::Wires,
    /// Raw TLB configuration words, by window.
    tlb: HashMap<u16, [u32; 3]>,
    /// Every non-GDDR tile's memory, by coordinate.
    tiles: HashMap<(u8, u8), Sparse>,
    /// Reads of each word since the last write: the unanswered-poll watch.
    polls: HashMap<((u8, u8), u64), u32>,
    counters: Counters,
}

impl DummyTransport {
    /// A card as `card` describes it: its ARC answers, its tiles empty, every core held.
    /// What it sends over `cables` goes to the cards opened with the same `wires`.
    pub fn new(card: Card, cables: &[crate::fixture::Cable], wires: rules::eth::Wires) -> Self {
        wires.reopen(card.card);
        let mut t = DummyTransport {
            card,
            cables: cables.to_vec(),
            wires,
            tlb: HashMap::new(),
            tiles: HashMap::new(),
            polls: HashMap::new(),
            counters: Counters::default(),
        };
        rules::arc::install(&t.card.clone(), &mut t.tiles);
        rules::eth::install(&t.card.clone(), cables, &mut t.tiles);
        t
    }

    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    /// Bytes of tile memory the dummy holds.
    pub fn resident_bytes(&self) -> usize {
        self.tiles.values().map(Sparse::bytes).sum()
    }

    /// Read a word of a tile as the host would see it, without the poll watch: for tests.
    pub fn peek32(&self, x: u8, y: u8, addr: u64) -> u32 {
        self.tiles.get(&(x, y)).map_or(0, |m| m.r32(addr))
    }

    /// The tile and device address a BAR offset reaches through its window.
    fn translate(&self, bar: Bar, offset: u64) -> Result<((u8, u8), u64), TransportError> {
        let kind = match bar {
            Bar::Bar0 => WindowKind::TwoMib,
            Bar::Bar4 => WindowKind::FourGib,
            Bar::Bar2 => {
                return Err(TransportError::Hazard {
                    address: offset,
                    reason: "the dummy card has no BAR2 (DBI/iATU)",
                })
            }
        };
        let size = kind.size();
        let index = match kind {
            WindowKind::TwoMib => (offset / size) as u16,
            WindowKind::FourGib => tlb::NUM_2MIB_WINDOWS + (offset / size) as u16,
        };
        let words = self.tlb.get(&index).ok_or(TransportError::Hazard {
            address: offset,
            reason: "an access through a TLB window the host never configured",
        })?;
        let (x, y, base) = decode(*words, kind);
        Ok(((x, y), (base << kind_shift(kind)) + offset % size))
    }

    fn enabled_eth(&self) -> u32 {
        let tags = &self.card.tags;
        tags.get(&tt_isa::arc::tag::ENABLED_ETH)
            .copied()
            .unwrap_or(0)
    }

    fn data_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> Result<(), TransportError> {
        let (tile, addr) = self.translate(bar, offset)?;
        if is_gddr(tile.0, tile.1) {
            self.counters.gddr_read += dst.len() as u64;
            dst.fill(0);
            return Ok(());
        }
        if rules::eth::is_eth_tile(tile) {
            if let Some(ep) = rules::eth::endpoint(self.enabled_eth(), tile) {
                let m = self.tiles.entry(tile).or_default();
                self.wires.receive((self.card.card, ep), m);
            }
        }
        if dst.len() == 4 && rules::eth::is_eth_tile(tile) {
            if let Some(v) = rules::eth::derived(tile, addr, &mut self.tiles) {
                self.polls.clear();
                dst.copy_from_slice(&v.to_le_bytes());
                return Ok(());
            }
        }
        if dst.len() == 4 {
            let n = self.polls.entry((tile, addr)).or_insert(0);
            *n += 1;
            if *n > POLL_LIMIT {
                return Err(TransportError::Io(std::io::Error::other(format!(
                    "dummy card {}: no rule answers the host's poll of {} at tile ({}, {}) \
                     ({:#x} = {:#x}, read {POLL_LIMIT} times with no write between): add the \
                     firmware's reply to tt-dummy's rules",
                    self.card.card,
                    rules::describe(tile, addr),
                    tile.0,
                    tile.1,
                    addr,
                    self.tiles.get(&tile).map_or(0, |m| m.r32(addr)),
                ))));
            }
        }
        match self.tiles.get(&tile) {
            Some(m) => m.read(addr, dst),
            None => dst.fill(0),
        }
        Ok(())
    }

    fn data_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> Result<(), TransportError> {
        let (tile, addr) = self.translate(bar, offset)?;
        self.polls.clear();
        if is_gddr(tile.0, tile.1) {
            self.counters.gddr_written += src.len() as u64;
            return Ok(());
        }
        let m = self.tiles.entry(tile).or_default();
        let before = rules::watched(tile, addr, src.len()).then(|| {
            let mut b = vec![0u8; src.len()];
            m.read(addr, &mut b);
            b
        });
        m.write(addr, src);
        if let Some(before) = before {
            let mut fx = Effects::default();
            let eth_mask = self.enabled_eth();
            rules::on_write(tile, addr, &before, src, &mut self.tiles, eth_mask, &mut fx)?;
            if addr == tt_isa::eth::mover::SEND_SEQ && rules::eth::is_eth_tile(tile) {
                let (ep, m) = (rules::eth::endpoint(eth_mask, tile), self.tiles.get(&tile));
                if let (Some(ep), Some(m)) = (ep, m) {
                    let seq = m.r32(addr);
                    self.wires.send(&self.cables, (self.card.card, ep), m, seq);
                }
            }
            self.counters.lists += fx.lists;
            self.counters.descriptors += fx.descriptors;
            self.counters.arc_messages += fx.arc_messages;
            self.counters.generations += fx.generations;
            self.counters.credits += fx.credits;
            if let Some(e) = fx.refused {
                return Err(TransportError::Io(std::io::Error::other(format!(
                    "dummy card {}: {e}",
                    self.card.card
                ))));
            }
        }
        Ok(())
    }
}

/// The shift of a window's local offset ([`WindowKind`]'s offset bits).
fn kind_shift(kind: WindowKind) -> u32 {
    match kind {
        WindowKind::TwoMib => 21,
        WindowKind::FourGib => 32,
    }
}

/// `count` bits from `first` of a 96-bit little-endian field.
fn bits(words: [u32; 3], first: u32, count: u32) -> u64 {
    let wide = (words[0] as u128) | ((words[1] as u128) << 32) | ((words[2] as u128) << 64);
    ((wide >> first) & ((1u128 << count) - 1)) as u64
}

/// The unicast target and local offset of a window's configuration (`TlbConfig::encode`'s
/// layout, reversed): `(x, y, local_offset)`.
fn decode(words: [u32; 3], kind: WindowKind) -> (u8, u8, u64) {
    let (offset_bits, f_x_end, f_y_end) = match kind {
        WindowKind::TwoMib => (43, 43, 49),
        WindowKind::FourGib => (32, 32, 38),
    };
    (
        bits(words, f_x_end, 6) as u8,
        bits(words, f_y_end, 6) as u8,
        bits(words, 0, offset_bits),
    )
}

impl Transport for DummyTransport {
    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        if bar == Bar::Bar0 && offset >= tlb::CONFIG_BASE {
            return Err(TransportError::Hazard {
                address: offset,
                reason: "TLB configuration registers are write-only",
            });
        }
        self.data_read(bar, offset, dst)
    }

    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        if bar == Bar::Bar0 && offset >= tlb::CONFIG_BASE {
            let reg = (offset - tlb::CONFIG_BASE) / 4;
            if src.len() != 4 || offset % 4 != 0 {
                return Err(TransportError::Misaligned {
                    bar,
                    offset,
                    len: src.len() as u64,
                    reason: "TLB configuration registers take aligned dwords",
                });
            }
            let (index, word) = ((reg / 3) as u16, (reg % 3) as usize);
            if index >= tlb::NUM_WINDOWS {
                return Err(TransportError::OutOfBounds {
                    bar,
                    offset,
                    len: 4,
                });
            }
            self.tlb.entry(index).or_default()[word] = u32::from_le_bytes(src.try_into().unwrap());
            return Ok(());
        }
        self.data_write(bar, offset, src)
    }

    fn config_read32(&mut self, offset: ConfigOffset) -> tt_device::Result<u32> {
        Ok(match offset {
            ConfigOffset::VendorDevice => {
                ((tt_device::DEVICE_ID_BLACKHOLE as u32) << 16)
                    | tt_device::VENDOR_ID_TENSTORRENT as u32
            }
            _ => 0,
        })
    }

    fn tick(&mut self, _n: u32) {}

    /// A card's answer: the host takes the silicon path.
    fn is_simulated(&self) -> bool {
        false
    }

    fn host_memory(&mut self, len: usize) -> tt_device::Result<Box<dyn HostMemory>> {
        Ok(Box::new(VecHostMemory {
            bytes: vec![0; len],
        }))
    }

    fn chip(&self) -> ChipId {
        ChipId(self.card.card)
    }
}

/// Host memory the dummy card "reaches": a `Vec`, so the host's staging paths run as on a card.
pub struct VecHostMemory {
    bytes: Vec<u8>,
}

impl HostMemory for VecHostMemory {
    fn noc_address(&self) -> u64 {
        HOST_NOC_BASE
    }
    fn len(&self) -> usize {
        self.bytes.len()
    }
    fn read(&self, offset: usize, dst: &mut [u8]) {
        dst.copy_from_slice(&self.bytes[offset..offset + dst.len()]);
    }
    fn write(&mut self, offset: usize, src: &[u8]) {
        self.bytes[offset..offset + src.len()].copy_from_slice(src);
    }
    fn with_bytes(&mut self, f: &mut dyn FnMut(&mut [u8])) {
        f(&mut self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_device::tlb::TlbConfig;
    use tt_isa::noc::{Noc0, NocCoord};

    #[test]
    fn the_window_decode_reverses_the_encoding() {
        for (kind, base) in [
            (WindowKind::TwoMib, 0x1234u64 << 21),
            (WindowKind::FourGib, 3u64 << 32),
        ] {
            let c = NocCoord::<Noc0>::new(13, 9).unwrap();
            let words = TlbConfig::unicast(base, c).encode(kind).unwrap();
            assert_eq!(decode(words, kind), (13, 9, base >> kind_shift(kind)));
        }
    }

    #[test]
    fn sparse_memory_reads_back_across_pages() {
        let mut m = Sparse::default();
        let data: Vec<u8> = (0..10_000u32).map(|i| i as u8).collect();
        m.write(4000, &data);
        let mut back = vec![0u8; data.len()];
        m.read(4000, &mut back);
        assert_eq!(back, data);
        assert_eq!(m.r32(100), 0);
    }
}
