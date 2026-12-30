//! A Blackhole device reached through TLB windows.
//!
//! Wraps a [`Transport`] with the two things every caller above it needs: a window
//! allocator, and transfers that are split so no access ever straddles a window.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tt_isa::noc::{niu, ChipId, NocCoord, NocId, TileType};
use tt_isa::tensix::{self, Core};

use crate::tlb::{self, KERNEL_RESERVED_WINDOW, NUM_WINDOWS};
use crate::{Bar, Result, Transport, TransportError};

mod fence;
mod window;
pub use fence::FencedWrite;
use window::Pool;
pub use window::{Window, USABLE_2MIB_WINDOWS};

/// A tile found by [`Device::discover_tiles`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile<N: NocId> {
    pub coord: NocCoord<N>,
    pub kind: TileType,
    /// Index of this tile within its type.
    pub index: u8,
    /// True if the tile is fused off and must not be used.
    pub harvested: bool,
}

/// What a [`Device`] has sent across its transport: PCIe on silicon.
///
/// Counted at the three places a `Device` touches a BAR -- data writes, data
/// reads, and TLB retargets -- so it covers everything above them, including
/// the core-control and ARC paths. `*_calls` counts transport calls, not bus
/// transactions: one call is one contiguous run of dword accesses.
///
/// Tensors live on the card, so a steady-state training step moves almost
/// nothing here, and a gate can say so by subtracting two snapshots.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Traffic {
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub write_calls: u64,
    pub read_calls: u64,
    /// How many of the writes were TLB retargets (three config dwords each).
    pub retargets: u64,
}

impl std::ops::Add for Traffic {
    type Output = Traffic;
    fn add(self, other: Traffic) -> Traffic {
        Traffic {
            bytes_written: self.bytes_written + other.bytes_written,
            bytes_read: self.bytes_read + other.bytes_read,
            write_calls: self.write_calls + other.write_calls,
            read_calls: self.read_calls + other.read_calls,
            retargets: self.retargets + other.retargets,
        }
    }
}

impl std::ops::Sub for Traffic {
    type Output = Traffic;
    fn sub(self, earlier: Traffic) -> Traffic {
        Traffic {
            bytes_written: self.bytes_written - earlier.bytes_written,
            bytes_read: self.bytes_read - earlier.bytes_read,
            write_calls: self.write_calls - earlier.write_calls,
            read_calls: self.read_calls - earlier.read_calls,
            retargets: self.retargets - earlier.retargets,
        }
    }
}

pub struct Device<T: Transport> {
    transport: T,
    chip: ChipId,
    pool: Arc<Mutex<Pool>>,
    traffic: Traffic,
    /// When this `Device` last released each core from reset, keyed by
    /// `(NoC index, x, y, core)`. Read by the local-data-RAM accessors, which
    /// must not touch a core's RAM during the zeroing that follows a release.
    pub(crate) released: HashMap<(u8, u8, u8, Core), Instant>,
    /// Did [`Device::open`] raise the chip to its busy operating point? If so,
    /// dropping the `Device` returns it to idle.
    busy: bool,
}

/// Who manages the chip's operating point (ARC `AICLK_GO_BUSY` / `GO_LONG_IDLE`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum PowerPolicy {
    /// Raise the chip to busy on open, and return it to idle on drop. The
    /// default, and what UMD does.
    #[default]
    Busy,
    /// Send nothing: the caller calls [`Device::set_busy`] itself, before any
    /// compute. For explicit power management.
    Manual,
}

/// Return the chip to its idle operating point if [`Device::open`] raised it.
///
/// **One `Device` per chip.** Busy/idle is chip-wide ARC state with no
/// reference count: if two `Device`s -- in this process or another, tt-metal
/// included -- hold the same chip, the first to drop idles it under the other,
/// which then computes at the operating point where the Matrix Unit's `Src`
/// reads are unreliable (divergence row 48). A failure here can only be
/// reported, not returned; the worst case is a chip left busy, which is safe.
impl<T: Transport> Drop for Device<T> {
    fn drop(&mut self) {
        if !self.busy {
            return;
        }
        let Ok(w) = self.alloc_window(crate::tlb::WindowKind::TwoMib) else {
            eprintln!(
                "tt-device: no TLB window to return chip {:?} to idle",
                self.chip
            );
            return;
        };
        if let Err(e) = self.set_busy(&w, false) {
            eprintln!(
                "tt-device: could not return chip {:?} to idle: {e}",
                self.chip
            );
        }
        self.free_window(w);
    }
}

/// The bulk path is memory-only; see [`Device::l1_write`].
fn refuse_non_l1<N: NocId>(coord: NocCoord<N>, address: u64, len: usize) -> Result<()> {
    let in_l1 = address
        .checked_add(len as u64)
        .is_some_and(|end| end <= tensix::L1_SIZE);
    if !tt_isa::noc::grid::is_tensix_geometry(coord.x(), coord.y()) || !in_l1 {
        return Err(TransportError::Hazard {
            address,
            reason: "the bulk (write-combining) path is for Tensix L1 and GDDR only; \
                     registers must go through Device::write",
        });
    }
    Ok(())
}

/// Refuse a plain access to the local-data-RAM aperture.
///
/// A baby RISC-V's local data RAM does not answer the NoC while its core is held
/// in soft reset: the request is never completed, the NoC hangs, and the ARC
/// recovers with a chip reset that drops the PCIe link. On a card passed through
/// to a VM that takes the host down (`silicon_local_ram.rs`). Whether a core is
/// in reset is state on the chip, not something a plain `read`/`write` knows, so
/// the aperture is only reachable through [`Device::local_ram_read`] and
/// [`Device::local_ram_write`], which check it.
///
/// Ethernet tiles map different registers at these addresses, which
/// [`Device::load_and_start_e1`] and [`Device::e1_reset_pc`] reach on their own.
fn refuse_local_ram_aperture(address: u64, len: usize) -> Result<()> {
    if touches_local_ram_aperture(address, len) {
        return Err(TransportError::Hazard {
            address,
            reason: "the local-data-RAM aperture hangs the NoC if the owning core is in \
                     reset; use Device::local_ram_read / local_ram_write",
        });
    }
    Ok(())
}

/// Does `[address, address + len)` touch the NoC-visible local-data-RAM
/// aperture (`0xFFB1_4000..0xFFB1_E000`)?
fn touches_local_ram_aperture(address: u64, len: usize) -> bool {
    let end = address.saturating_add(len as u64);
    address < tensix::LOCAL_DATA_RAM_NOC_END && end > tensix::LOCAL_DATA_RAM_NOC_BASE
}

impl<T: Transport> Device<T> {
    /// Take ownership of a transport and confirm it is a Blackhole.
    ///
    /// Every address constant in this crate is Blackhole-specific; against another
    /// part they are merely plausible, which is the worst kind of wrong.
    pub fn open(transport: T) -> Result<Self> {
        Self::open_with_power(transport, PowerPolicy::Busy)
    }

    /// [`Device::open`], choosing who manages the chip's operating point.
    ///
    /// [`PowerPolicy::Busy`] is what `open` does. [`PowerPolicy::Manual`] sends no
    /// power message on open or on drop: the caller owns the operating point and
    /// must call [`Device::set_busy`] before any compute, because at idle the
    /// Matrix Unit's `Src` reads are unreliable (divergence row 48). For power
    /// management that raises the clock only around work.
    pub fn open_with_power(mut transport: T, power: PowerPolicy) -> Result<Self> {
        transport.verify_is_blackhole()?;

        // Window 201 belongs to the kernel driver and must never be handed out --
        // honoured on the simulator too, where there is no driver to collide with,
        // so that allocation behaviour is identical on silicon.
        // Where a driver arbitrates windows between processes, each one is claimed from it as first
        // needed and kept for the life of the `Device` ([`Transport::claim_window`]): the free list
        // starts empty and holds only claimed windows.
        let free: Vec<u16> = match transport.arbitrates_windows() {
            true => Vec::new(),
            false => (0..NUM_WINDOWS)
                .filter(|&i| i != KERNEL_RESERVED_WINDOW)
                .collect(),
        };

        // Taken from the transport rather than assumed: a transport is one chip,
        // and it is the only thing that knows which. Asserting it here instead
        // would let a `Device` claim to be a chip it does not address.
        let chip = transport.chip();

        let mut dev = Device {
            transport,
            chip,
            pool: Arc::new(Mutex::new(Pool {
                free,
                shadow: [None; NUM_WINDOWS as usize],
            })),
            released: HashMap::new(),
            busy: false,
            traffic: Traffic::default(),
        };

        // Compute needs the busy operating point; see `Device::set_busy`. Held
        // for the life of the `Device`, and given back by `Drop`, as UMD's
        // `LocalChip` does. The ARC message touches only the ARC tile, which is
        // safe before the harvesting mask or the translation state is known.
        if power == PowerPolicy::Busy && !dev.transport.is_simulated() {
            let w = dev.alloc_window(crate::tlb::WindowKind::TwoMib)?;
            let result = dev.set_busy(&w, true);
            dev.free_window(w);
            result?;
            dev.busy = true;
        }
        Ok(dev)
    }

    /// Everything this `Device` has moved across its transport so far.
    pub fn traffic(&self) -> Traffic {
        self.traffic
    }

    pub fn chip(&self) -> ChipId {
        self.chip
    }

    pub fn transport(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Advance simulated time. A no-op against silicon.
    pub fn tick(&mut self, n: u32) {
        self.transport.tick(n);
    }

    /// Write `data` to `address` in the tile at `coord`, through `window`.
    ///
    /// Splits the transfer so that no single access straddles a window boundary,
    /// retargeting the window as it goes.
    ///
    /// Refuses the local-data-RAM aperture; see [`Device::local_ram_write`].
    pub fn write<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        data: &[u8],
    ) -> Result<()> {
        refuse_local_ram_aperture(address, data.len())?;
        self.write_unchecked(window, coord, address, data)
    }

    /// [`Device::write`] without the aperture refusal, for the accessors that
    /// have established the access is safe.
    pub(crate) fn write_unchecked<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        data: &[u8],
    ) -> Result<()> {
        self.send(window, coord, address, data, T::bar_write)
    }

    /// Write `data` into a Tensix tile's L1, by the fast path.
    ///
    /// The bulk path ([`Transport::bar_write_bulk`]: write-combining on silicon)
    /// is only for memory, and this is the one way to reach it at a Tensix tile:
    /// the coordinate must have Tensix geometry and the range must lie inside
    /// L1, so no register -- all of which sit at `0xFF..` addresses, or on the
    /// ARC and PCIe tiles -- can be written this way. Use [`Device::write`] for
    /// anything else.
    pub fn l1_write<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        data: &[u8],
    ) -> Result<()> {
        refuse_non_l1(coord, address, data.len())?;
        self.write_memory(window, coord, address, data)
    }

    /// Read a Tensix tile's L1 by the fast path. See [`Device::l1_write`].
    pub fn l1_read<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        out: &mut [u8],
    ) -> Result<()> {
        refuse_non_l1(coord, address, out.len())?;
        self.read_memory(window, coord, address, out)
    }

    /// The bulk write, for callers that have established `address` is memory.
    pub(crate) fn write_memory<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        data: &[u8],
    ) -> Result<()> {
        self.send(window, coord, address, data, T::bar_write_bulk)
    }

    /// The bulk read. See [`Device::write_memory`].
    pub(crate) fn read_memory<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        out: &mut [u8],
    ) -> Result<()> {
        self.fetch(window, coord, address, out, T::bar_read_bulk)
    }

    /// Read from `address` in the tile at `coord` into `out`, through `window`.
    ///
    /// Refuses the local-data-RAM aperture; see [`Device::local_ram_read`].
    pub fn read<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        out: &mut [u8],
    ) -> Result<()> {
        refuse_local_ram_aperture(address, out.len())?;
        self.read_unchecked(window, coord, address, out)
    }

    /// [`Device::read`] without the aperture refusal.
    pub(crate) fn read_unchecked<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        out: &mut [u8],
    ) -> Result<()> {
        self.fetch(window, coord, address, out, T::bar_read)
    }

    /// Write `data` a window's worth at a time, each piece by `put`.
    fn send<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        data: &[u8],
        put: impl Fn(&mut T, Bar, u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        for chunk in Chunks::new(window, address, data.len())? {
            let at = self.point_at(window, coord, &chunk)?;
            self.traffic.write_calls += 1;
            self.traffic.bytes_written += chunk.bytes.len() as u64;
            put(
                &mut self.transport,
                window.kind.bar(),
                at,
                &data[chunk.bytes],
            )?;
        }
        Ok(())
    }

    /// Fill `out` a window's worth at a time, each piece by `get`.
    fn fetch<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        out: &mut [u8],
        get: impl Fn(&mut T, Bar, u64, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        for chunk in Chunks::new(window, address, out.len())? {
            let at = self.point_at(window, coord, &chunk)?;
            self.traffic.read_calls += 1;
            self.traffic.bytes_read += chunk.bytes.len() as u64;
            get(
                &mut self.transport,
                window.kind.bar(),
                at,
                &mut out[chunk.bytes],
            )?;
        }
        Ok(())
    }

    /// Point `window` at `chunk`'s addresses, and say where in its BAR they start.
    fn point_at<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        chunk: &Chunk,
    ) -> Result<u64> {
        self.retarget(window, coord, chunk.window_base)?;
        let aperture = tlb::window_bar_offset(window.index).expect("allocated window");
        Ok(aperture + chunk.offset_in_window)
    }

    /// Read one dword from a tile.
    pub fn read32<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
    ) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.read(window, coord, address, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    /// Write one dword to a tile.
    pub fn write32<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        address: u64,
        value: u32,
    ) -> Result<()> {
        self.write(window, coord, address, &value.to_le_bytes())
    }

    /// Identify the tile at `coord`, or `None` if nothing answers there.
    ///
    /// Reads `NOC_ENDPOINT_ID` and `NIU_CFG_0` through NoC #0's NIU, the same probe
    /// `ethdump.c:462-474` uses to walk the grid.
    pub fn probe_tile<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
    ) -> Result<Option<Tile<N>>> {
        let endpoint = self.read32(window, coord, niu::NOC0_BASE + niu::NOC_ENDPOINT_ID)?;
        if endpoint == 0 || endpoint == u32::MAX {
            return Ok(None);
        }
        let cfg = self.read32(window, coord, niu::NOC0_BASE + niu::NIU_CFG_0)?;
        Ok(Some(Tile {
            coord,
            kind: TileType::from_endpoint_id(endpoint),
            index: tt_isa::noc::endpoint_tile_index(endpoint),
            harvested: cfg & niu::NIU_CFG_0_HARVESTED != 0,
        }))
    }

    /// Walk a rectangle of the NoC grid, reporting every tile that answers.
    ///
    /// Discovery rather than hardcoding: which tiles are present depends on
    /// harvesting, and whether coordinates are translated depends on `NIU_CFG_0`
    /// bit 14. Probing survives both.
    pub fn discover_tiles<N: NocId>(
        &mut self,
        window: &Window,
        xs: Range<u8>,
        ys: Range<u8>,
    ) -> Result<Vec<Tile<N>>> {
        let mut found = Vec::new();
        for y in ys.clone() {
            for x in xs.clone() {
                let Some(coord) = NocCoord::<N>::new(x, y) else {
                    continue;
                };
                if let Some(tile) = self.probe_tile(window, coord)? {
                    found.push(tile);
                }
            }
        }
        Ok(found)
    }
}

/// A piece of a transfer that one setting of a window reaches.
#[derive(Debug, PartialEq, Eq)]
struct Chunk {
    /// Window-aligned device address this piece needs the window pointed at.
    window_base: u64,
    offset_in_window: u64,
    /// The caller's bytes it moves.
    bytes: Range<usize>,
}

/// A transfer's [`Chunk`]s, in address order.
struct Chunks {
    address: u64,
    window_size: u64,
    /// The caller's bytes not yet given out.
    left: Range<usize>,
}

impl Chunks {
    /// Refuses a range that leaves the address space, before any of it is accessed.
    fn new(window: &Window, address: u64, len: usize) -> Result<Self> {
        if address.checked_add(len as u64).is_none() {
            return Err(TransportError::OutOfBounds {
                bar: window.kind.bar(),
                offset: address,
                len: len as u64,
            });
        }
        Ok(Chunks {
            address,
            window_size: window.kind.size(),
            left: 0..len,
        })
    }
}

impl Iterator for Chunks {
    type Item = Chunk;

    fn next(&mut self) -> Option<Chunk> {
        if self.left.is_empty() {
            return None;
        }
        let offset_in_window = self.address % self.window_size;
        let room = self.window_size - offset_in_window;
        let len = room.min(self.left.len() as u64);
        let start = self.left.start;
        self.left.start += len as usize;
        let chunk = Chunk {
            window_base: self.address - offset_in_window,
            offset_in_window,
            bytes: start..self.left.start,
        };
        self.address += len;
        Some(chunk)
    }
}

#[cfg(test)]
mod tests;
