//! Where staged pages land: the card's GDDR through a TLB window, or memory
//! in host tests. A slot range is one 4 KiB page or a contiguous run of them, so a
//! batch of staged blocks is one write.

use std::collections::BTreeMap;

use mflashkv::BLOCK_BYTES;
use tt_device::{Device, HostMemory, Transport, Window};
use tt_isa::dm::{op, Mover};
use tt_isa::dram::{DramRange, ALIGN};
use tt_isa::l1::DATA;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::dm::{DataMover, DmError, WriteNoc};

/// Why a sink operation failed.
#[derive(Debug)]
pub enum SinkError {
    /// The device transport refused the access.
    Transport(tt_device::TransportError),
    /// The mover refused or failed a list.
    Mover(DmError),
    /// A mock sink was asked for a range it never saw.
    Missing(u64),
}

impl std::fmt::Display for SinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SinkError::Transport(e) => write!(f, "{e}"),
            SinkError::Mover(e) => write!(f, "mover: {e:?}"),
            SinkError::Missing(off) => write!(f, "mock sink has nothing at {off:#x}"),
        }
    }
}

impl std::error::Error for SinkError {}

impl From<tt_device::TransportError> for SinkError {
    fn from(e: tt_device::TransportError) -> Self {
        SinkError::Transport(e)
    }
}

/// A destination for KV pages: `write_pages` lands `data` (a whole number of
/// 4 KiB pages) at `range`, `read_pages` reads it back.
pub trait KvSink {
    fn write_pages(&mut self, range: DramRange, data: &[u8]) -> Result<(), SinkError>;
    fn read_pages(&mut self, range: DramRange, out: &mut [u8]) -> Result<(), SinkError>;
}

/// The real sink: PCIe DMA into GDDR through a TLB window
/// (`Device::dram_write`/`dram_read`, which fence the write so every NoC
/// endpoint sees it).
pub struct CardSink<'a, T: Transport> {
    pub dev: &'a mut Device<T>,
    pub window: &'a Window,
}

impl<T: Transport> KvSink for CardSink<'_, T> {
    fn write_pages(&mut self, range: DramRange, data: &[u8]) -> Result<(), SinkError> {
        Ok(self.dev.dram_write(self.window, range, data)?)
    }
    fn read_pages(&mut self, range: DramRange, out: &mut [u8]) -> Result<(), SinkError> {
        Ok(self.dev.dram_read(self.window, range, out)?)
    }
}

/// A host-only sink: pages kept in a map keyed by range offset, for tests of the
/// bridge without a card.
#[derive(Default)]
pub struct MockSink {
    pub mem: BTreeMap<u64, Vec<u8>>,
}

/// L1 scratch the DMA hops through, in the data arena (what a bare mover list
/// uses — see `step172_encoded_reads`), offset so `l1 % ALIGN == host % ALIGN`.
/// One 64 KiB hop at a time keeps it inside `DATA`.
const L1_BASE: u64 = DATA.base;
const HOP: u32 = 64 * 1024;

/// A sink that moves pages with the card's own DMA through a pinned host page.
/// The movers split the way `tt_isa::dm::Mover::permits` requires: B (NoC #0)
/// runs `HOST_READ`/`READ`/`HOST_WRITE`, NC runs `WRITE` (L1->GDDR). Upload is
/// `HOST_READ` host->L1 then `WRITE` L1->GDDR; download the reverse. Owns both
/// movers it starts on `tile`.
pub struct DmaSink<'a, T: Transport> {
    dev: &'a mut Device<T>,
    window: &'a Window,
    b: Option<DataMover<Noc0>>,
    nc: Option<DataMover<Noc0>>,
    host: Box<dyn HostMemory>,
}

impl<'a, T: Transport> DmaSink<'a, T> {
    /// Start the B and NC movers on `tile` and take `host` as the pinned
    /// staging page (`host` must be pinned for the card's NoC —
    /// `Transport::host_memory`).
    pub fn new(
        dev: &'a mut Device<T>,
        window: &'a Window,
        tile: NocCoord<Noc0>,
        host: Box<dyn HostMemory>,
    ) -> Result<Self, SinkError> {
        let dram = dev.dram_grid(window).map_err(SinkError::Transport)?;
        let b = DataMover::start_on(
            dev,
            window,
            tile,
            &dram,
            Mover::B,
            tt_firmware_images::DM_B.1,
        )
        .map_err(SinkError::Mover)?;
        let nc = DataMover::start_on(
            dev,
            window,
            tile,
            &dram,
            Mover::NC,
            tt_firmware_images::DM_NC.1,
        )
        .map_err(SinkError::Mover)?;
        // GDDR writes go out on NoC #1, as `Session::enable_dram` sets (`WRITE_NOC`
        // starts zeroed, i.e. NoC #0, which a GDDR-bound write must not use).
        nc.set_write_noc(dev, window, WriteNoc::Noc1)
            .map_err(SinkError::Mover)?;
        Ok(Self {
            dev,
            window,
            b: Some(b),
            nc: Some(nc),
            host,
        })
    }

    /// The pinned staging page, to fill before a `write_pages` DMA.
    pub fn host(&mut self) -> &mut dyn HostMemory {
        &mut *self.host
    }

    fn l1_at(&self) -> u32 {
        (L1_BASE + self.host.noc_address() % ALIGN) as u32
    }
}

impl<T: Transport> KvSink for DmaSink<'_, T> {
    fn write_pages(&mut self, range: DramRange, data: &[u8]) -> Result<(), SinkError> {
        assert_eq!(range.len() as usize, data.len());
        assert!(range.len() % BLOCK_BYTES as u64 == 0, "whole 4 KiB pages");
        // SAFETY: the card's movers are not at the staging page between operations
        // (the previous `run_list` has completed).
        unsafe {
            self.host
                .with_bytes(0..data.len(), &mut |buf| buf.copy_from_slice(data));
        };
        let h = self.host.noc_address();
        let l1 = self.l1_at();
        let ch = u32::from(range.channel().index());
        let mut off = 0u64;
        while off < range.len() {
            let hop = (range.len() - off).min(u64::from(HOP));
            let host = h + off;
            // B: host -> L1.
            self.b
                .as_mut()
                .expect("alive until drop")
                .run_list(
                    self.dev,
                    self.window,
                    &[[
                        op::HOST_READ,
                        host as u32,
                        (host >> 32) as u32,
                        0,
                        l1,
                        hop as u32,
                        0,
                        0,
                    ]],
                )
                .map_err(SinkError::Mover)?;
            // NC: L1 -> GDDR, one entry per 4 KiB page.
            let mut writes = Vec::with_capacity((hop / BLOCK_BYTES as u64) as usize);
            let mut p = 0u64;
            while p < hop {
                writes.push([
                    op::WRITE,
                    ch,
                    0,
                    (range.offset() + off + p) as u32,
                    l1 + p as u32,
                    BLOCK_BYTES as u32,
                    0,
                    0,
                ]);
                p += BLOCK_BYTES as u64;
            }
            self.nc
                .as_mut()
                .expect("alive until drop")
                .run_list(self.dev, self.window, &writes)
                .map_err(SinkError::Mover)?;
            off += hop;
        }
        Ok(())
    }

    fn read_pages(&mut self, range: DramRange, out: &mut [u8]) -> Result<(), SinkError> {
        assert_eq!(range.len() as usize, out.len());
        let h = self.host.noc_address();
        let l1 = self.l1_at();
        let ch = u32::from(range.channel().index());
        let mut off = 0u64;
        while off < range.len() {
            let hop = (range.len() - off).min(u64::from(HOP));
            let host = h + off;
            // B: GDDR -> L1 -> host, both B-permitted ops in one list. The
            // WAIT between them matters: list entries pipeline, and without it
            // the HOST_WRITE can ship the L1 contents from before the READ
            // (the session's downloads put a WAIT between the two as well).
            self.b
                .as_mut()
                .expect("alive until drop")
                .run_list(
                    self.dev,
                    self.window,
                    &[
                        [
                            op::READ,
                            ch,
                            0,
                            (range.offset() + off) as u32,
                            l1,
                            hop as u32,
                            0,
                            0,
                        ],
                        [op::WAIT, 0, 0, 0, 0, 0, 0, 0],
                        [
                            op::HOST_WRITE,
                            host as u32,
                            (host >> 32) as u32,
                            0,
                            l1,
                            hop as u32,
                            0,
                            0,
                        ],
                    ],
                )
                .map_err(SinkError::Mover)?;
            // SAFETY: the card's HOST_WRITE list has completed, so nothing on the card
            // reads or writes this range.
            unsafe {
                self.host
                    .with_bytes(off as usize..off as usize + hop as usize, &mut |buf| {
                        out[off as usize..off as usize + hop as usize].copy_from_slice(buf);
                    });
            };
            off += hop;
        }
        Ok(())
    }
}

impl<T: Transport> Drop for DmaSink<'_, T> {
    fn drop(&mut self) {
        if let Some(m) = self.b.take() {
            let _ = m.stop(self.dev, self.window);
        }
        if let Some(m) = self.nc.take() {
            let _ = m.stop(self.dev, self.window);
        }
    }
}

impl KvSink for MockSink {
    fn write_pages(&mut self, range: DramRange, data: &[u8]) -> Result<(), SinkError> {
        assert_eq!(range.len() as usize, data.len());
        self.mem.insert(range.offset(), data.to_vec());
        Ok(())
    }
    fn read_pages(&mut self, range: DramRange, out: &mut [u8]) -> Result<(), SinkError> {
        let page = self
            .mem
            .get(&range.offset())
            .ok_or_else(|| SinkError::Missing(range.offset()))?;
        out.copy_from_slice(page);
        Ok(())
    }
}
