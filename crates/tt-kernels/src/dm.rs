//! Moving data between GDDR and a Tensix tile's L1, on the tile itself.
//!
//! A [`DataMover`] is the `dm_b` image (`tt_isa::dm`) resident on RISCV B of
//! one Tensix tile. With one, a tensor that lives in DRAM reaches the tile's L1
//! -- where the unpackers can read it -- and a result goes back, with only a
//! descriptor crossing PCIe. Phase 9's point: the data never does.

use std::time::{Duration, Instant};

use tt_device::core_control::CYCLES_PER_POLL;
use tt_device::{Device, Transport, TransportError, Window};
use tt_isa::dataflow::{Channel, Endpoint};
use tt_isa::dm::{self, op, record, Descriptor, Entry, Mover, Transform};
use tt_isa::dram::{Dram, DramRange};
use tt_isa::mailbox::{offset, status};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{NocCoord, NocId};

/// Why a data-mover operation did not complete.
#[derive(Debug)]
pub enum DmError {
    Transport(TransportError),
    /// A descriptor the mover would refuse, refused here first, with its
    /// `tt_isa::dm::error` code.
    Invalid(u32),
    /// The mover refused the descriptor with this code.
    Mover(u32),
    /// Not finished within the deadline. `stuck`: what the list it waited on held and the tile's
    /// credit words, read on the time-out path only ([`DataMover::stuck_list`]); empty where it
    /// was not read.
    TimedOut {
        seq: u32,
        done: u32,
        stuck: String,
    },
    /// B did not reach its prologue.
    NotStarted,
    /// The write NoC asked for is one this mover's image does not have: only
    /// NC writes on NoC #1 (`tt_isa::dm::write_noc`); B writes on NoC #0.
    WriteNoc {
        mover: dm::Mover,
        noc: WriteNoc,
    },
    /// Queued list `list` failed with this code (`tt_isa::dm::QUEUE_ERROR`);
    /// the queue has stopped.
    Queued {
        list: u32,
        code: u32,
    },
    /// The mover's list ring (`ring` entries, `tt_isa::dm::LIST_MAX`, and its
    /// `tt_isa::dm::QUEUE_LEN` slots) has no room for `need` more entries
    /// unless list `held` finishes first, and `held` waits for the host
    /// ([`DataMover::enqueue_held`]: a gate the host opens after queueing):
    /// waiting would never end. Queue less, or open the gate
    /// ([`DataMover::release_held`]) first.
    RingFull {
        need: u32,
        ring: u32,
        held: u32,
    },
    /// List `seq` made no progress (last finished: `done`) while another unit's queue had
    /// stopped on a refusal ([`DataMover::drain_watching`]): this unit waits, at a barrier, for a
    /// unit that will never arrive. The refusal is the other unit's to report.
    PeerRefused {
        seq: u32,
        done: u32,
    },
    /// The mover's own words (`[SEQ, DONE, ERROR, QUEUE_HEAD, QUEUE_DONE, QUEUE_ERROR,
    /// QUEUE_ERROR_AT]`) were not all zero once its image ran, though the host zeroed them with
    /// the core held ([`DataMover::start_on`]): something else wrote them.
    Unsettled {
        words: [u32; 7],
    },
}

impl From<TransportError> for DmError {
    fn from(e: TransportError) -> Self {
        DmError::Transport(e)
    }
}

impl std::fmt::Display for DmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DmError::Transport(e) => write!(f, "{e}"),
            DmError::Invalid(c) => write!(
                f,
                "descriptor refused before submission (code {c}, {})",
                tt_isa::dm::error::name(*c)
            ),
            DmError::Mover(c) => write!(
                f,
                "the data mover refused the descriptor (code {c}, {})",
                tt_isa::dm::error::name(*c)
            ),
            DmError::TimedOut { seq, done, stuck } => {
                write!(f, "descriptor {seq} did not finish (last finished: {done})")?;
                if !stuck.is_empty() {
                    write!(f, "; {stuck}")?;
                }
                Ok(())
            }
            DmError::NotStarted => write!(f, "RISCV B did not start the data mover"),
            DmError::WriteNoc { mover, noc } => {
                write!(f, "{:?} writes on NoC #0 only; {noc:?} is NC's", mover.core)
            }
            DmError::Queued { list, code } => {
                write!(
                    f,
                    "queued list {list} failed (code {code}, {}); the queue has stopped",
                    tt_isa::dm::error::name(*code)
                )?;
                if *list == 0 {
                    // The mover's own refusal names the list, from 1.
                    write!(
                        f,
                        " (no failed list: an error word the mover did not write)"
                    )?;
                }
                Ok(())
            }
            DmError::Unsettled { words } => write!(
                f,
                "the data mover's words [seq done error queue_head queue_done queue_error \
                 queue_error_at] were {words:x?} once it started, after the host zeroed them"
            ),
            DmError::PeerRefused { seq, done } => write!(
                f,
                "descriptor {seq} waits (last finished: {done}) behind another unit's queue, \
                 stopped on a refusal"
            ),
            DmError::RingFull { need, ring, held } => write!(
                f,
                "the mover's {ring}-entry list ring has no room for {need} more entries until \
                 list {held} finishes, and list {held} waits for the host (a gate not yet \
                 opened): queue less, or open the gate first"
            ),
        }
    }
}

impl std::error::Error for DmError {}

pub type Result<T> = std::result::Result<T, DmError>;

/// How long a queue may make no progress before [`DataMover::drain_watching`] asks whether
/// another unit's queue has stopped on a refusal, and again every as long: short against the
/// deadline (a second), long against a list's run.
pub const PEER_WATCH: Duration = Duration::from_millis(20);

/// The mover's words [`DataMover::start_on`] reads before it zeroes them
/// ([`DataMover::found_at_start`]): its single descriptor's sequence, completion and error, and its
/// queue's head, completion, error and failed list.
pub const FOUND_WORDS: [u64; 7] = [
    dm::SEQ,
    dm::DONE,
    dm::ERROR,
    dm::QUEUE_HEAD,
    dm::QUEUE_DONE,
    dm::QUEUE_ERROR,
    dm::QUEUE_ERROR_AT,
];

/// [`DataMover::drain_watching`]'s question: has another unit's queue stopped on a refusal?
pub type PeerQuestion<'a, T> = dyn FnMut(&mut Device<T>) -> bool + 'a;

/// [`PEER_WATCH`] on ttsim, in simulated cycles (against its 50M-cycle budget).
pub const PEER_WATCH_CYCLES: u64 = 1_000_000;

/// Where a list of `n` entries fits in the queue's ring (`tt_isa::dm::LIST`,
/// `LIST_MAX` entries) beside the lists in flight, oldest first, the next
/// free entry being `write_at`: after the newest, or wrapped to the start
/// before the oldest. Never across the end: the mover reads a list as one run.
fn ring_room(
    in_flight: &std::collections::VecDeque<(u32, u32, u32)>,
    write_at: u32,
    n: u32,
) -> Option<u32> {
    let max = dm::LIST_MAX;
    let Some(&(_, oldest, _)) = in_flight.front() else {
        return Some(0);
    };
    if write_at > oldest {
        if write_at + n <= max {
            Some(write_at)
        } else if n <= oldest {
            Some(0)
        } else {
            None
        }
    } else if write_at + n <= oldest {
        Some(write_at)
    } else {
        None
    }
}

/// What a mover's in-flight cap cost it ([`DataMover::throttle`]).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Throttle {
    /// Requests that waited for room under the cap.
    pub stalls: u32,
    /// Tile-counter cycles they waited, in total (wrapping).
    pub cycles: u32,
}

impl std::ops::Add for Throttle {
    type Output = Throttle;
    fn add(self, o: Throttle) -> Throttle {
        Throttle {
            stalls: self.stalls.wrapping_add(o.stalls),
            cycles: self.cycles.wrapping_add(o.cycles),
        }
    }
}

/// Which NIU a mover's GDDR writes go out on ([`DataMover::set_write_noc`],
/// `tt_isa::dm::write_noc`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WriteNoc {
    Noc0,
    Noc1,
    /// Write entries take turns, NoC #0 first in each list.
    Alternate,
}

impl From<Niu> for WriteNoc {
    fn from(n: Niu) -> Self {
        match n {
            Niu::Noc0 => WriteNoc::Noc0,
            Niu::Noc1 => WriteNoc::Noc1,
        }
    }
}

/// What the host does about a list that reads or writes L1 outside the data arena
/// (`tt_isa::l1::DATA`): the mover's own regions, the images and the mailboxes are not a list's to name.
/// Enforced unless `TT_CONTAIN` is `report` (print each violation and carry on, the survey that found
/// the whole simulator suite names none) or `off`. Both modes' hosts; a list that was checked cannot
/// aim a read at the mover's key, ring or image.
#[derive(Copy, Clone, Eq, PartialEq)]
enum Containment {
    Off,
    /// Print each violation to stderr (the survey of which lists name other regions).
    Report,
    Enforce,
}

fn containment() -> Containment {
    use std::sync::OnceLock;
    static MODE: OnceLock<Containment> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TT_CONTAIN").as_deref() {
        Ok("report") => Containment::Report,
        Ok("off") => Containment::Off,
        _ => Containment::Enforce,
    })
}

/// A program-restore list's check ([`DataMover::enqueue_program_restore`]): on B, at most
/// `dm::LIST_MAX` entries, each a plain `READ` (no transform) whose whole L1 range lies in
/// `tt_isa::l1::PROGRAM_CACHE`, decoded against the chip's `usable` channels as the mover will.
pub fn check_program_restore(mover: Mover, usable: u32, reads: &[[u32; 8]]) -> Result<()> {
    if reads.is_empty() || reads.len() > dm::LIST_MAX as usize {
        return Err(DmError::Invalid(dm::error::LENGTH));
    }
    if mover != Mover::B {
        return Err(DmError::Invalid(dm::error::DIRECTION));
    }
    for e in reads {
        if e[0] != op::READ {
            return Err(DmError::Invalid(dm::error::OP));
        }
        match Entry::decode(usable, *e).map_err(DmError::Invalid)? {
            Entry::Move {
                descriptor,
                transform: Transform::None,
            } if tt_isa::l1::PROGRAM_CACHE
                .contains(descriptor.l1 as u64, descriptor.range.len()) => {}
            _ => return Err(DmError::Invalid(dm::error::RANGE)),
        }
    }
    Ok(())
}

/// `op`'s access of `len` bytes at L1 address `l1` lies in `arena`: the data arena, or the trace
/// arena while a capture plans into it ([`DataMover::set_arena`]).
fn contained(arena: tt_isa::l1::Region, op: u32, l1: u32, len: u64) -> Result<()> {
    let mode = containment();
    if mode == Containment::Off || arena.contains(l1 as u64, len) {
        return Ok(());
    }
    if mode == Containment::Report {
        eprintln!("CONTAIN op={op:#x} l1={l1:#x} len={len}");
        return Ok(());
    }
    Err(DmError::Invalid(dm::error::RANGE))
}

/// [`Entry::decode`], and a read or write's L1 range must be in `arena` ([`contained`]).
fn decode_contained(
    arena: tt_isa::l1::Region,
    usable: u32,
    e: [u32; 8],
) -> std::result::Result<(), u32> {
    match Entry::decode(usable, e)? {
        Entry::Move { descriptor, .. } => {
            contained(arena, e[0], descriptor.l1, descriptor.range.len())
                .map_err(|_| dm::error::RANGE)?;
        }
        Entry::CopyWords {
            src,
            dst,
            count,
            src_stride,
            dst_stride,
            reps,
            src_rep,
            dst_rep,
            halfwords,
        } => {
            let width = if halfwords { 2u64 } else { 4u64 };
            for (at, stride, step) in [(src, src_stride, src_rep), (dst, dst_stride, dst_rep)] {
                let end = at as u64
                    + (reps - 1) as u64 * step as u64
                    + (count - 1) as u64 * stride as u64
                    + width;
                if (at as u64) < arena.base || end > arena.end {
                    return Err(dm::error::RANGE);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// The resident mover on one tile.
pub struct DataMover<N: NocId> {
    tile: NocCoord<N>,
    mover: Mover,
    usable: u8,
    seq: u32,
    /// Lists enqueued so far (`tt_isa::dm::QUEUE_HEAD`).
    head: u32,
    /// Enqueued lists not yet seen finished: `(number, first entry,
    /// entries)`, oldest first.
    in_flight: std::collections::VecDeque<(u32, u32, u32)>,
    /// The ring entry the next list is written from.
    write_at: u32,
    /// What the image said it can do (`dm::CAPS`), read as it started.
    caps: u32,
    /// What the mover's own words held before the host zeroed them to start it
    /// ([`DataMover::found_at_start`]).
    found: [u32; FOUND_WORDS.len()],
    /// Where this mover's [`op::WRITE_L1`] entries may write ([`DataMover::set_l1_writes`]): none
    /// until the session says.
    l1_writes: L1Writes,
    /// Lists queued whose completion the host must enable ([`DataMover::enqueue_held`]) and
    /// has not yet ([`DataMover::release_held`]).
    held: Vec<u32>,
    /// The Ethernet tiles this mover's [`op::WRITE_L1`] and [`op::CREDIT`] entries may reach
    /// ([`DataMover::set_eth_writes`]): none until a ring names them.
    eth_writes: EthWrites,
    /// The NIU its writes go out on, as last set ([`DataMover::set_write_noc`]): an Ethernet
    /// tile is written only on NoC #1.
    write_noc: std::cell::Cell<WriteNoc>,
    /// What this mover's lists may name in L1, as the host checks them: `tt_isa::l1::DATA`, or
    /// `tt_isa::l1::TRACE_ARENA` while a capture plans into it ([`DataMover::set_arena`]).
    arena: tt_isa::l1::Region,
    /// How long a descriptor may take on silicon. On ttsim the budget is
    /// simulated cycles instead, since the simulator's clock only moves when
    /// ticked.
    pub deadline: Duration,
}

impl<N: NocId> DataMover<N> {
    /// Load `image` (`tt_firmware_images::DM_B`'s bytes) on `tile`'s RISCV B and
    /// start it, for the channels of `dram`.
    ///
    /// `tile` must be the coordinate the host addresses the tile by: the mover
    /// uses it as the return address of its reads.
    pub fn start<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: NocCoord<N>,
        dram: &Dram,
        image: &[u8],
    ) -> Result<Self> {
        Self::start_on(d, w, tile, dram, Mover::B, image)
    }

    /// [`DataMover::start`] on `mover`'s core: RISCV B, or RISCV NC with
    /// `tt_firmware_images::DM_NC`'s bytes, loaded at the top of L1 and
    /// reached through the stub at NC's reset PC
    /// (`Device::load_and_start_nc`). Each mover has its own mailbox, ring and
    /// scratch (`tt_isa::dm::Mover`), so B's and NC's run side by side.
    pub fn start_on<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: NocCoord<N>,
        dram: &Dram,
        mover: Mover,
        image: &[u8],
    ) -> Result<Self> {
        if image.len() as u64 > mover.image_max {
            return Err(DmError::NotStarted);
        }
        // Held first: a mover image still running (a recovery that dropped the host's handle,
        // a session given back with `into_device`) would act on the words below as they change
        // -- a queue head zeroed under a `QUEUE_DONE` it had reached is lists to run, from slots
        // of the last process.
        d.set_core_reset(w, tile, mover.core, true)?;
        let mut found = [0u32; FOUND_WORDS.len()];
        for (f, &word) in found.iter_mut().zip(FOUND_WORDS.iter()) {
            *f = d.read32(w, tile, mover.at(word))?;
        }
        d.write32(w, tile, mover.at(dm::MY_X), tile.x() as u32)?;
        d.write32(w, tile, mover.at(dm::MY_Y), tile.y() as u32)?;
        d.write32(w, tile, mover.at(dm::USABLE), dram.usable_mask() as u32)?;
        // L1 survives between processes, and so does every word of the mover's own: a stale
        // `TRACE` from a profiled run would have the mover store to a timestamper ttsim does not
        // model; the queue's words, its slots and its single descriptor are written whole.
        let slots = (0..dm::QUEUE_LEN as u64).map(|i| dm::QUEUE_SLOTS + 4 * i);
        for word in FOUND_WORDS
            .iter()
            .copied()
            .chain([
                dm::OP,
                dm::CHANNEL,
                dm::PORT,
                dm::DRAM_OFFSET,
                dm::L1_ADDR,
                dm::LEN,
                dm::TRACE,
                dm::THROTTLE_STALLS,
                dm::THROTTLE_CYCLES,
                dm::WRITE_NOC,
                dm::READ_FAST,
                dm::CAPS,
                dm::TRACE_PROGRESS,
                dm::TRACE_WINDOW,
                dm::PROBE_GATHER,
                dm::BARRIER_POLL,
                dm::BARRIER_RET,
                dm::CREDIT_RET,
                dm::ACK_WAIT,
                dm::ACK_WAIT + 4,
            ])
            .chain(slots)
        {
            d.write32(w, tile, mover.at(word), 0)?;
        }
        // B's own reads' cap: `TILE_IN_FLIGHT_CAP`, or `TT_IN_FLIGHT_CAP` (a development knob,
        // decode-to-bandwidth.md Phase 8, "The stream's rate": whether a lower cap evens the NoC's
        // service between units). NC's writes keep the tile cap.
        let cap = match mover.core {
            tt_isa::tensix::Core::B => std::env::var("TT_IN_FLIGHT_CAP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(dm::TILE_IN_FLIGHT_CAP),
            _ => dm::TILE_IN_FLIGHT_CAP,
        };
        d.write32(w, tile, mover.at(dm::IN_FLIGHT_CAP), cap)?;
        if mover.core == tt_isa::tensix::Core::B {
            // The prefetch reads' cap: `PREFETCH_CAP_DEFAULT`, or `TT_PREFETCH_CAP` (a development
            // knob, decode-to-bandwidth.md Phase 8; 0 is `TILE_IN_FLIGHT_CAP`).
            let cap = std::env::var("TT_PREFETCH_CAP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(dm::PREFETCH_CAP_DEFAULT);
            d.write32(w, tile, mover.at(dm::PREFETCH_CAP), cap)?;
            // A weight stream's reads' cap: `STREAM_CAP_DEFAULT`, or `TT_STREAM_CAP` (a development
            // knob, decode-to-bandwidth.md Phase 8; 0 is `TILE_IN_FLIGHT_CAP`).
            // `TT_STREAM_CAP_BF16`, a BF16 weights' stream's (`dm::stream_caps`).
            let env = |key: &str, default: u32| {
                std::env::var(key)
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(default)
            };
            let caps = dm::stream_caps(
                env("TT_STREAM_CAP", dm::STREAM_CAP_DEFAULT),
                env("TT_STREAM_CAP_BF16", dm::STREAM_CAP_BF16_DEFAULT),
            );
            d.write32(w, tile, mover.at(dm::STREAM_CAP), caps)?;
            // Split barriers (`dm::SPLIT_BARRIERS`, on by default); a session re-applies its own
            // setting.
            d.write32(
                w,
                tile,
                mover.at(dm::SPLIT_BARRIERS),
                u32::from(SPLIT_BARRIERS_DEFAULT),
            )?;
            d.write32(w, tile, mover.at(dm::SPLIT_EARLY), 0)?;
        }
        let status_at = mover.mailbox + offset::STATUS;
        d.write32(w, tile, status_at, 0)?;
        match mover.core {
            tt_isa::tensix::Core::NC => d.load_and_start_nc(w, tile, image, mover.image_base)?,
            core => d.load_and_start(w, tile, core, image, mover.image_base)?,
        }
        let started = d.wait_for_mailbox(
            w,
            tile,
            status_at,
            mover.mailbox + offset::PANIC_CODE,
            1_000_000,
            |s| s == status::RUNNING,
        )?;
        started.map_err(|_| DmError::NotStarted)?;
        // What this image was built to do: written as `firmware_main` starts, after the
        // status word the wait above is for.
        let caps = d
            .wait_for_mailbox(
                w,
                tile,
                mover.at(dm::CAPS),
                mover.mailbox + offset::PANIC_CODE,
                1_000_000,
                |c| c & dm::caps::VALID != 0,
            )?
            .map_err(|_| DmError::NotStarted)?;
        // Nothing but this image writes them now, and it has queued nothing.
        let mut words = [0u32; 7];
        for (v, word) in words.iter_mut().zip(FOUND_WORDS) {
            *v = d.read32(w, tile, mover.at(word))?;
        }
        if words != [0; 7] {
            return Err(DmError::Unsettled { words });
        }
        Ok(DataMover {
            tile,
            mover,
            usable: dram.usable_mask(),
            seq: 0,
            head: 0,
            in_flight: Default::default(),
            write_at: 0,
            caps,
            found,
            l1_writes: L1Writes::default(),
            held: Vec::new(),
            eth_writes: EthWrites::default(),
            write_noc: std::cell::Cell::new(WriteNoc::Noc0),
            arena: tt_isa::l1::DATA,
            deadline: Duration::from_secs(1),
        })
    }

    /// What [`FOUND_WORDS`] held before the host zeroed them to start this mover: what the
    /// mover before it (this process's, or a previous process's) left behind.
    pub fn found_at_start(&self) -> [u32; FOUND_WORDS.len()] {
        self.found
    }

    pub fn tile(&self) -> NocCoord<N> {
        self.tile
    }

    /// Let this mover's [`op::WRITE_L1`] entries write into `writes` (see [`L1Writes`]); the
    /// default admits none. Host state only: what a list is checked against before it is queued.
    pub fn set_l1_writes(&mut self, writes: L1Writes) -> Result<()> {
        let listed = tt_isa::l1::LISTED;
        if [&writes.window, &writes.reads]
            .into_iter()
            .any(|w| !w.is_empty() && (w.start < listed.base || w.end > listed.end))
        {
            return Err(DmError::Invalid(dm::error::RANGE));
        }
        if writes
            .tiles
            .iter()
            .any(|&(x, y)| !tt_isa::noc::grid::is_tensix_geometry(x, y))
        {
            return Err(DmError::Invalid(dm::error::RANGE));
        }
        self.l1_writes = writes;
        Ok(())
    }

    /// Let this mover's [`op::WRITE_L1`] and [`op::CREDIT`] entries reach the Ethernet tiles of
    /// `writes` (into their ring's TX slots and doorbell, which the card's decode checks:
    /// `tt_isa::eth::tensix_may_write`, `tensix_may_credit`). NC's only, and only while its writes
    /// go out on NoC #1 ([`DataMover::set_write_noc`]), checked as each list is: E1 is on NoC #1,
    /// and base firmware on E0 uses NoC #0. Host state only.
    pub fn set_eth_writes(&mut self, writes: EthWrites) -> Result<()> {
        if self.mover != dm::Mover::NC && !writes.tiles.is_empty() {
            return Err(DmError::Invalid(dm::error::DIRECTION));
        }
        self.eth_writes = writes;
        Ok(())
    }

    /// Let this mover's lists name `arena` in L1: `tt_isa::l1::DATA`, or `tt_isa::l1::TRACE_ARENA`
    /// while a capture plans into it (`docs/completed-plans/decode-to-bandwidth.md` Phase 8, P3). Host state
    /// only: what a list is checked against before it is queued.
    pub fn set_arena(&mut self, arena: tt_isa::l1::Region) -> Result<()> {
        if arena != tt_isa::l1::DATA && arena != tt_isa::l1::TRACE_ARENA {
            return Err(DmError::Invalid(dm::error::RANGE));
        }
        self.arena = arena;
        Ok(())
    }

    /// Which core's mover this is, and where its mailbox and ring are.
    pub fn mover(&self) -> Mover {
        self.mover
    }

    /// NC's waits since they were last taken, in tile cycles, in `tt_isa::dataflow::NcWait` order
    /// (`tt_isa::dataflow::NC_WAITS`; counted only by an image built with the profile feature),
    /// and zeroed. `None` for B. Dev-facing.
    pub fn take_nc_waits<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
    ) -> Result<Option<[u32; 8]>> {
        use tt_isa::dataflow::{NC_WAITS, NC_WAIT_WORDS};
        if self.mover != dm::Mover::NC {
            return Ok(None);
        }
        let mut out = [0u32; NC_WAIT_WORDS as usize];
        for (k, v) in out.iter_mut().enumerate() {
            let at = NC_WAITS + k as u64 * 4;
            *v = d.read32(w, self.tile, at)?;
            d.write32(w, self.tile, at, 0)?;
        }
        Ok(Some(out))
    }

    /// What the in-flight cap (`tt_isa::noc::niu::InFlight`) has cost this
    /// mover since it started: the requests that waited for room, and the tile
    /// cycles they waited. Two PCIe reads; not on any hot path.
    pub fn throttle<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<Throttle> {
        Ok(Throttle {
            stalls: d.read32(w, self.tile, self.mover.at(dm::THROTTLE_STALLS))?,
            cycles: d.read32(w, self.tile, self.mover.at(dm::THROTTLE_CYCLES))?,
        })
    }

    /// Cap this mover's prefetch reads (`dm::TXN_PREFETCH`) in flight at `cap` from its next list
    /// (0: `dm::TILE_IN_FLIGHT_CAP`). A mover starts at `dm::PREFETCH_CAP_DEFAULT`.
    pub fn set_prefetch_cap<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        cap: u32,
    ) -> Result<()> {
        d.write32(w, self.tile, self.mover.at(dm::PREFETCH_CAP), cap)?;
        Ok(())
    }

    /// Cap this mover's requests in flight at `cap` from its next list: 0 for
    /// `tt_isa::noc::niu::MAX_IN_FLIGHT`, otherwise clamped to
    /// `1..=MAX_IN_FLIGHT`. A mover starts at `dm::TILE_IN_FLIGHT_CAP`; this is
    /// for the gates that force the throttle and the benchmarks that compare
    /// caps.
    pub fn set_in_flight_cap<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        cap: u32,
    ) -> Result<()> {
        d.write32(w, self.tile, self.mover.at(dm::IN_FLIGHT_CAP), cap)?;
        Ok(())
    }

    /// Whether this mover's image can stamp its work (`dm::caps::STAMPS`, the firmware's `profile`
    /// feature): what profiling needs.
    pub fn stamps(&self) -> bool {
        self.caps & dm::caps::STAMPS != 0
    }

    /// Split each barrier from this mover's next list (`tt_isa::dm::SPLIT_BARRIERS`): arrive at
    /// once, and wait only before the first later entry that is not its own control. Only RISCV
    /// B's images have it (the `profile` image too); NC's and the gather probe's ignore it.
    pub fn set_split_barriers<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        on: bool,
    ) -> Result<()> {
        d.write32(
            w,
            self.tile,
            self.mover.at(dm::SPLIT_BARRIERS),
            u32::from(on),
        )?;
        Ok(())
    }

    /// How many entries this mover has run under a split barrier since it started
    /// (`tt_isa::dm::SPLIT_EARLY`, wrapping): RISCV B's, for gates.
    pub fn split_early<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<u32> {
        Ok(d.read32(w, self.tile, self.mover.at(dm::SPLIT_EARLY))?)
    }

    /// Issue this mover's GDDR reads through the fast path from its next list
    /// (`tt_isa::dm::READ_FAST`), or back through the path that writes every
    /// initiator register per request. Off at start. Only RISCV B reads: NC's
    /// image ignores it.
    ///
    /// The fast path is `noc_async_read_set_state` / `_with_state` on request
    /// initiator 1 of NoC #0 (`NoC/MemoryMap.md`, "NIU Request Initiators"): the
    /// words that do not change between reads are written once per list and
    /// each request writes only the address words and what changed. Its output
    /// is gated byte-identical to the other path's on the simulator and on card
    /// 0 (`step118_mover_fast_path`: initiator 1 keeps its registers). It saves
    /// about 17 ns of the ~0.48 us a request costs, 3-4% on every shape
    /// (`silicon_perf::mover_read_fast_path`), so it stays opt-in.
    pub fn set_read_fast<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        fast: bool,
    ) -> Result<()> {
        d.write32(w, self.tile, self.mover.at(dm::READ_FAST), u32::from(fast))?;
        Ok(())
    }

    /// Send this mover's GDDR writes out through `noc` from its next list
    /// (`tt_isa::dm::WRITE_NOC`): NoC #0 with the reads, NoC #1 on port 1 of
    /// every channel, or each in turn. Reads and barriers stay on NoC #0.
    /// Only NC's image has the NoC #1 path: B refuses anything but NoC #0.
    pub fn set_write_noc<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        noc: impl Into<WriteNoc>,
    ) -> Result<()> {
        let noc = noc.into();
        if noc != WriteNoc::Noc0 && self.mover != dm::Mover::NC {
            return Err(DmError::WriteNoc {
                mover: self.mover,
                noc,
            });
        }
        let word = match noc {
            WriteNoc::Noc0 => dm::write_noc::NOC0,
            WriteNoc::Noc1 => dm::write_noc::NOC1,
            WriteNoc::Alternate => dm::write_noc::ALTERNATE,
        };
        d.write32(w, self.tile, self.mover.at(dm::WRITE_NOC), word)?;
        self.write_noc.set(noc);
        Ok(())
    }

    /// Copy all of `from` into this tile's L1 at `to_l1`, through the channel's
    /// endpoint `port`. Returns once the data is in L1.
    pub fn read<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        from: DramRange,
        port: u8,
        to_l1: u32,
    ) -> Result<()> {
        self.run(d, w, op::READ, from, port, to_l1)
    }

    /// Copy `to.len()` bytes of this tile's L1 at `from_l1` over all of `to`.
    /// Returns once the DRAM tile has acknowledged every write.
    pub fn write<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        from_l1: u32,
        to: DramRange,
        port: u8,
    ) -> Result<()> {
        self.run(d, w, op::WRITE, to, port, from_l1)
    }

    /// Run a list of entries ([`Entry`]: reads, writes, transposed tile reads)
    /// as one descriptor: the list is written to L1 in one bulk write, and the
    /// mover waits for all of it before reporting done.
    pub fn run_list<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<()> {
        for chunk in entries.chunks(dm::LIST_MAX as usize) {
            self.submit_list(d, w, chunk)?;
            self.wait(d, w)?;
        }
        Ok(())
    }

    /// The first half of [`DataMover::run_list`] for at most
    /// `tt_isa::dm::LIST_MAX` entries: check them, write them and start the
    /// mover, without waiting. [`DataMover::wait`] is the other half; the host
    /// can start other tiles' work in between.
    pub fn submit_list<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        if entries.len() > dm::LIST_MAX as usize {
            return Err(DmError::Invalid(dm::error::LENGTH));
        }
        // The mover's own checks, run first, so a bad entry costs no PCIe.
        self.check(entries)?;
        let bytes: Vec<u8> = entries
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        d.l1_write(w, self.tile, self.mover.list, &bytes)?;
        d.write32(w, self.tile, self.mover.at(dm::OP), op::LIST)?;
        d.write32(w, self.tile, self.mover.at(dm::LEN), entries.len() as u32)?;
        self.seq = self.seq.wrapping_add(1).max(1);
        d.write32(w, self.tile, self.mover.at(dm::SEQ), self.seq)?;
        Ok(())
    }

    fn run<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        op: u32,
        range: DramRange,
        port: u8,
        l1: u32,
    ) -> Result<()> {
        let words = [
            (self.mover.at(dm::OP), op),
            (self.mover.at(dm::CHANNEL), range.channel().index() as u32),
            (self.mover.at(dm::PORT), port as u32),
            (self.mover.at(dm::DRAM_OFFSET), range.offset() as u32),
            (self.mover.at(dm::L1_ADDR), l1),
            (self.mover.at(dm::LEN), range.len() as u32),
        ];
        // The mover's own check, run first, so a bad descriptor costs no PCIe.
        let [(_, o), (_, c), (_, p), (_, off), (_, a), (_, n)] = words;
        if !self.mover.permits(o) {
            return Err(DmError::Invalid(dm::error::DIRECTION));
        }
        Descriptor::decode(self.usable as u32, o, c, p, off, a, n).map_err(DmError::Invalid)?;
        for (at, v) in words {
            d.write32(w, self.tile, at, v)?;
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        d.write32(w, self.tile, self.mover.at(dm::SEQ), self.seq)?;
        self.wait(d, w)
    }

    /// Check `entries` as the mover will, so a bad entry costs no PCIe: a
    /// plain entry decoded, a record expanded and every entry it makes decoded.
    fn check(&self, entries: &[[u32; 8]]) -> Result<()> {
        self.check_as(self.mover, entries)
    }

    /// [`DataMover::check`] for `mover`'s direction: a packet's writer
    /// section is NC's, whichever mover it is queued on.
    fn check_as(&self, mover: Mover, entries: &[[u32; 8]]) -> Result<()> {
        if entries.is_empty() || entries.len() > dm::LIST_MAX as usize {
            return Err(DmError::Invalid(dm::error::LENGTH));
        }
        let usable = self.usable as u32;
        if entries[0][0] == op::PAIR {
            if self.mover != Mover::B
                || tt_isa::dataflow::packet_length(entries[0]).map_err(DmError::Invalid)?
                    != entries.len()
            {
                return Err(DmError::Invalid(dm::error::LENGTH));
            }
            self.check_as(Mover::B, &entries[1..1 + entries[0][1] as usize])?;
            let writer_end = 1 + entries[0][1] as usize + entries[0][2] as usize;
            self.check_as(Mover::NC, &entries[1 + entries[0][1] as usize..writer_end])?;
            check_pair(&entries[..writer_end]).map_err(DmError::Invalid)?;
            if entries[0][4] != 0 {
                if entries[writer_end][0] != op::BARRIER {
                    return Err(DmError::Invalid(dm::error::OP));
                }
                self.check_as(Mover::B, &entries[writer_end..])?;
            }
            return Ok(());
        }
        let mut i = 0;
        while i < entries.len() {
            if entries[i][0] == op::LOOP {
                if mover != Mover::B {
                    return Err(DmError::Invalid(dm::error::DIRECTION));
                }
                let check_one = |e: [u32; 8]| {
                    decode_contained(self.arena, usable, e)?;
                    let ethernet = matches!(e[0], op::WRITE_L1 | op::CREDIT)
                        && u8::try_from(e[1])
                            .ok()
                            .zip(u8::try_from(e[2]).ok())
                            .is_some_and(|(x, y)| tt_isa::noc::grid::is_ethernet_translated(x, y));
                    if ethernet {
                        return Err(dm::error::DIRECTION);
                    }
                    if matches!(
                        e[0],
                        op::WRITE_L1 | op::WRITE_L1_MCAST | op::READ_L1 | op::CREDIT
                    ) && !self.l1_writes.admits(e)
                    {
                        return Err(dm::error::RANGE);
                    }
                    let credits = tt_isa::dm::CREDITS..tt_isa::dm::CREDITS_END;
                    if e[0] == op::WAIT_CREDIT && !credits.contains(&(e[1] as u64)) {
                        contained(self.arena, op::WAIT_CREDIT, e[1], 4)
                            .map_err(|_| dm::error::RANGE)?;
                    }
                    Ok(())
                };
                let (reps, delta_entries, body_len, _gen_step) =
                    dm::validate_loop(&entries[i..]).map_err(DmError::Invalid)?;
                let total = 1 + delta_entries + body_len;
                let mut body = [[0u32; 8]; dm::TRACE_CHUNK_ENTRIES as usize];
                body[..body_len].copy_from_slice(&entries[i + 1 + delta_entries..i + total]);
                let deltas = &entries[i + 1..i + 1 + delta_entries];
                for iter in 0..reps {
                    if iter > 0 {
                        for d in deltas {
                            for pair in d.chunks_exact(2) {
                                let (pos, step) = (pair[0], pair[1]);
                                if pos == 0 && step == 0 {
                                    continue;
                                }
                                let (ei, wi) = dm::loop_delta_unpack(pos);
                                body[ei][wi] = body[ei][wi].wrapping_add(step);
                            }
                        }
                    }
                    let mut k = 0;
                    while k < body_len {
                        let n = record::len(body[k][0]).max(1);
                        if n == 1 {
                            check_one(body[k]).map_err(DmError::Invalid)?;
                        } else {
                            record::expand(&body[k..k + n], check_one).map_err(DmError::Invalid)?;
                        }
                        k += n;
                    }
                }
                i += total;
                continue;
            }
            let n = record::len(entries[i][0]);
            if !mover.permits(entries[i][0]) {
                return Err(DmError::Invalid(dm::error::DIRECTION));
            }
            if n == 1 {
                decode_contained(self.arena, usable, entries[i]).map_err(DmError::Invalid)?;
                let e = entries[i];
                let ethernet = matches!(e[0], op::WRITE_L1 | op::CREDIT)
                    && u8::try_from(e[1])
                        .ok()
                        .zip(u8::try_from(e[2]).ok())
                        .is_some_and(|(x, y)| tt_isa::noc::grid::is_ethernet_translated(x, y));
                if ethernet {
                    if mover != dm::Mover::NC || self.write_noc.get() != WriteNoc::Noc1 {
                        return Err(DmError::Invalid(dm::error::DIRECTION));
                    }
                    if !self.eth_writes.tiles.contains(&(e[1] as u8, e[2] as u8)) {
                        return Err(DmError::Invalid(dm::error::RANGE));
                    }
                } else if matches!(
                    entries[i][0],
                    op::WRITE_L1 | op::WRITE_L1_MCAST | op::READ_L1 | op::CREDIT
                ) && !self.l1_writes.admits(entries[i])
                {
                    return Err(DmError::Invalid(dm::error::RANGE));
                }
                // A credit word waited on is this tile's, in what its lists may name, or one of
                // its op-level credit words (`tt_isa::dm::CREDITS`), which no arena holds.
                let credits = tt_isa::dm::CREDITS..tt_isa::dm::CREDITS_END;
                if entries[i][0] == op::WAIT_CREDIT && !credits.contains(&(entries[i][1] as u64)) {
                    contained(self.arena, op::WAIT_CREDIT, entries[i][1], 4)?;
                }
            } else {
                let rec = entries
                    .get(i..i + n)
                    .ok_or(DmError::Invalid(dm::error::LENGTH))?;
                record::expand(rec, |e| decode_contained(self.arena, usable, e))
                    .map_err(DmError::Invalid)?;
            }
            i += n;
        }
        Ok(())
    }

    /// Queue a list (`tt_isa::self.mover.at(dm::QUEUE_HEAD)`) and return its number, without
    /// waiting for it -- only, if the ring or the slots are full, for the
    /// oldest lists to finish. [`DataMover::wait_for`] waits for a number.
    /// The single-descriptor path ([`DataMover::submit_list`]) must not be in
    /// use meanwhile.
    pub fn enqueue<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.check(entries)?;
        self.enqueue_checked(d, w, entries)
    }

    /// [`DataMover::enqueue`] for a list whose completion **the host** must enable -- one held at
    /// a gate (`op::WAIT_CREDIT` on a word the host sets once everything is queued) or any other
    /// wait only the host ends. It must fit the ring now, with nothing to wait for; and until
    /// [`DataMover::release_held`], an enqueue that would have to wait for room is refused
    /// ([`DmError::RingFull`]) rather than left waiting for a list that cannot finish (two gated
    /// benches deadlocked so: a 513-entry list in two chunks behind the 512-entry ring,
    /// `docs/learnings/silicon-operating-notes.md`).
    pub fn enqueue_held<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.check(entries)?;
        let n = entries.len() as u32;
        let fits = |m: &Self| m.room(n).is_some() && m.in_flight.len() < dm::QUEUE_LEN as usize;
        if !fits(self) {
            self.refresh(d, w)?;
        }
        if !fits(self) {
            return Err(DmError::RingFull {
                need: n,
                ring: dm::LIST_MAX,
                held: self
                    .held
                    .first()
                    .copied()
                    .or(self.in_flight.front().map(|f| f.0))
                    .unwrap_or(0),
            });
        }
        let list = self.enqueue_checked(d, w, entries)?;
        self.held.push(list);
        Ok(list)
    }

    /// The host has enabled list `list` ([`DataMover::enqueue_held`]): its gate is open, and an
    /// enqueue may wait for it again.
    pub fn release_held(&mut self, list: u32) {
        self.held.retain(|&h| h != list);
    }

    /// Check `entries` as [`DataMover::enqueue`] will before it writes them:
    /// the same decode, so a caller that times the check apart from the queue
    /// ([`DataMover::enqueue_checked`]) refuses exactly what `enqueue` would.
    pub fn check_list(&self, entries: &[[u32; 8]]) -> Result<()> {
        self.check(entries)
    }

    /// [`DataMover::enqueue`] for entries [`DataMover::check_list`] passed on
    /// this mover just now. Nothing checks them again: an unchecked list can
    /// hang a card, so a caller passes the very entries it checked.
    pub fn enqueue_checked<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.enqueue_form(d, w, entries)
    }

    /// [`DataMover::enqueue`] with nothing checked at all: for the gates that send a card a
    /// malformed or forged entry on purpose, to see that the card refuses it. Never for a list
    /// that came from anywhere else.
    #[doc(hidden)]
    pub fn enqueue_raw<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.enqueue_form(d, w, entries)
    }

    /// Queue `reads`, each a program's words that the B mover copies from GDDR into this unit's
    /// program cache (`Session::restore_programs`, `docs/plans/roadmap.md` item 1a). The one list
    /// that may write the program cache: every other list's moves stay in the arena
    /// ([`contained`]), and lists never name the cache (`tt_isa::l1::LISTED`). Each entry must be
    /// a plain `READ` on B whose whole L1 range lies in `tt_isa::l1::PROGRAM_CACHE`; which ranges,
    /// and that the words are a program the session placed there, is the caller's bookkeeping
    /// (`ProgramCache::restore` returned `Upload` for exactly that range). A kernel after them
    /// waits for them to land (the mover's `KERNEL` and `LAUNCH` wait for B's reads).
    pub fn enqueue_program_restore<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        reads: &[[u32; 8]],
    ) -> Result<u32> {
        self.check_program_restore(reads)?;
        self.enqueue_form(d, w, reads)
    }

    /// [`DataMover::enqueue_program_restore`]'s check ([`check_program_restore`]).
    pub fn check_program_restore(&self, reads: &[[u32; 8]]) -> Result<()> {
        check_program_restore(self.mover, self.usable as u32, reads)
    }

    /// Queue `entries` as they are: what [`DataMover::enqueue_checked`] and the others share.
    fn enqueue_form<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        let n = entries.len() as u32;
        let mut refreshed = false;
        let first = loop {
            // The host's own record of what is in flight is conservative --
            // a list it has not seen finish holds its slot -- so it only
            // reads the queue's progress (two uncached PCIe reads, most of an
            // enqueue's cost on many tiles, checklist 9.17) when that record
            // says the ring or the slots are full. A failed list is reported
            // at the next wait or sync instead.
            if let Some(at) = self.room(n) {
                if self.in_flight.len() < dm::QUEUE_LEN as usize {
                    break at;
                }
            }
            if !refreshed {
                self.refresh(d, w)?;
                refreshed = true;
                continue;
            }
            // Full: wait for the oldest list, which frees its slot and entries -- unless a
            // list the host must enable is still queued: then the wait would never end.
            self.held
                .retain(|h| self.in_flight.iter().any(|f| f.0 == *h));
            if let Some(&held) = self.held.first() {
                return Err(DmError::RingFull {
                    need: n,
                    ring: dm::LIST_MAX,
                    held,
                });
            }
            let oldest = self
                .in_flight
                .front()
                .expect("full means something in flight")
                .0;
            self.wait_for(d, w, oldest)?;
        };
        let bytes: Vec<u8> = entries
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        d.l1_write(
            w,
            self.tile,
            self.mover.list + first as u64 * dm::ENTRY_BYTES,
            &bytes,
        )?;
        let slot = self.mover.at(dm::QUEUE_SLOTS) + (self.head % dm::QUEUE_LEN) as u64 * 4;
        d.write32(w, self.tile, slot, dm::queue_slot(first, n))?;
        self.head = self.head.wrapping_add(1);
        d.write32(w, self.tile, self.mover.at(dm::QUEUE_HEAD), self.head)?;
        self.in_flight.push_back((self.head, first, n));
        self.write_at = first + n;
        Ok(self.head)
    }

    fn room(&self, n: u32) -> Option<u32> {
        ring_room(&self.in_flight, self.write_at, n)
    }

    /// Read how far the queue has got, forgetting the lists that finished;
    /// a failed list is reported, with its number.
    ///
    /// `QUEUE_DONE` first, and the error word only while a list is left: the mover counts a list
    /// done only once it has succeeded, and stops at one that fails, so a queue done through its
    /// last list has nothing to report. One uncached read a unit for a drained queue, where it was
    /// two (and three more in [`DataMover::wait_for`]): a sync is a read a unit
    /// (`docs/plans/replay-start.md` on `w9-replay-start`, "The sync").
    pub fn refresh<T: Transport>(&mut self, d: &mut Device<T>, w: &Window) -> Result<u32> {
        if self.in_flight.is_empty() {
            return Ok(self.head);
        }
        let done = d.read32(w, self.tile, self.mover.at(dm::QUEUE_DONE))?;
        while let Some(&(number, _, _)) = self.in_flight.front() {
            if (done.wrapping_sub(number) as i32) >= 0 {
                self.in_flight.pop_front();
            } else {
                break;
            }
        }
        if !self.in_flight.is_empty() {
            let error = d.read32(w, self.tile, self.mover.at(dm::QUEUE_ERROR))?;
            if error != dm::error::NONE {
                let at = d.read32(w, self.tile, self.mover.at(dm::QUEUE_ERROR_AT))?;
                return Err(DmError::Queued {
                    list: at,
                    code: error,
                });
            }
        }
        Ok(done)
    }

    /// Wait until list `number` (from [`DataMover::enqueue`]) has finished.
    /// Fails if a list fails, or if the queue makes no progress for the
    /// deadline (on ttsim, for a budget of simulated cycles).
    pub fn wait_for<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        number: u32,
    ) -> Result<()> {
        self.wait_for_watching(d, w, number, None)
    }

    /// [`DataMover::drain`], and while the queue makes no progress, every [`PEER_WATCH`] (on
    /// ttsim, [`PEER_WATCH_CYCLES`] simulated cycles) `peer_refused` asked whether another unit's
    /// queue has stopped on a refusal: if so, [`DmError::PeerRefused`] at once. A unit whose op
    /// ends at a barrier waits there for every unit of the op; one that refused never arrives, so
    /// without the question the wait ran to the deadline and reported this unit's time-out, not the
    /// refusal. A queue that moves is never asked about.
    pub fn drain_watching<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        peer_refused: &mut PeerQuestion<'_, T>,
    ) -> Result<()> {
        self.wait_for_watching(d, w, self.head, Some(peer_refused))
    }

    fn wait_for_watching<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        number: u32,
        mut peer_refused: Option<&mut PeerQuestion<'_, T>>,
    ) -> Result<()> {
        let simulated = d.transport().is_simulated();
        let first = self.refresh(d, w)?;
        // Done already, as a sync finds most queues: no more reads.
        if (first.wrapping_sub(number) as i32) >= 0 {
            return Ok(());
        }
        let (mut last, mut since, mut ticks) = (first, Instant::now(), 0u64);
        let (mut watched, mut watched_ticks) = (Instant::now(), 0u64);
        let mut trace_progress = d.read32(w, self.tile, self.mover.at(dm::TRACE_PROGRESS))?;
        loop {
            let done = self.refresh(d, w)?;
            if (done.wrapping_sub(number) as i32) >= 0 {
                return Ok(());
            }
            if done != last {
                (last, since, ticks) = (done, Instant::now(), 0);
                (watched, watched_ticks) = (Instant::now(), 0);
            }
            let due = match simulated {
                true => ticks >= watched_ticks + PEER_WATCH_CYCLES,
                false => watched.elapsed() >= PEER_WATCH,
            };
            if let Some(refused) = peer_refused.as_mut().filter(|_| due) {
                (watched, watched_ticks) = (Instant::now(), ticks);
                if refused(d) {
                    return Err(DmError::PeerRefused { seq: number, done });
                }
            }
            let stuck = if simulated {
                ticks > 50_000_000
            } else {
                since.elapsed() > self.deadline
            };
            if stuck {
                // A replay is one queue entry, but may contain thousands of
                // kernels and copies. Completed chunks establish progress
                // without extending the budget for an actually stalled chunk.
                let progress = d.read32(w, self.tile, self.mover.at(dm::TRACE_PROGRESS))?;
                if progress != trace_progress {
                    trace_progress = progress;
                    (since, ticks) = (Instant::now(), 0);
                    continue;
                }
                if std::env::var("TT_STALL_DUMP").is_ok_and(|v| v == "1") {
                    self.dump_stall(d, w);
                }
                eprintln!(
                    "data mover: list {number} on tile ({}, {}) timed out (last finished {done}); reading the list and the credit words",
                    self.tile.x(),
                    self.tile.y()
                );
                let stuck = self.stuck_list(d, w, done);
                eprintln!("data mover: {stuck}");
                return Err(DmError::TimedOut {
                    seq: number,
                    done,
                    stuck,
                });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// The list a time-out waited on, as the tile holds it, and the tile's credit words: read on the
    /// time-out path only, so a hang names what it waits for (a `WAIT_CREDIT` and the word it polls,
    /// a `CALL`, a barrier) where the queue's numbers alone do not. The list after `done` is the
    /// one running: the mover counts a list done only once it has finished.
    fn stuck_list<T: Transport>(&self, d: &mut Device<T>, w: &Window, done: u32) -> String {
        use tt_isa::dm::op;
        let running = done.wrapping_add(1);
        let Some(&(_, first, n)) = self.in_flight.iter().find(|f| f.0 == running) else {
            return format!("list {running} is not one this host queued");
        };
        let name = |code: u32| match code {
            op::READ => "READ".to_string(),
            op::WRITE => "WRITE".to_string(),
            op::WAIT => "WAIT".to_string(),
            op::BARRIER => "BARRIER".to_string(),
            op::CALL => "CALL".to_string(),
            op::PAIR => "PAIR".to_string(),
            op::PAIR_CALL => "PAIR_CALL".to_string(),
            op::CREDIT => "CREDIT".to_string(),
            op::WAIT_CREDIT => "WAIT_CREDIT".to_string(),
            c => format!("{c:#x}"),
        };
        // The credit word an address names, if it is one.
        let word = |a: u32| {
            (0..dm::CREDIT_WORDS)
                .find(|&i| dm::credit_word(i) == a)
                .map_or_else(|| format!("{a:#x}"), |i| format!("credit {i}"))
        };
        let shown = n.min(6);
        let mut entries = Vec::new();
        for e in 0..shown {
            let at = self.mover.list + (first + e) as u64 * dm::ENTRY_BYTES;
            let words: Vec<u32> = (0..8)
                .map(|k| d.read32(w, self.tile, at + 4 * k).unwrap_or(u32::MAX))
                .collect();
            entries.push(match words[0] {
                op::WAIT_CREDIT | op::CREDIT => {
                    format!("{} {} {:#x}", name(words[0]), word(words[1]), words[2])
                }
                c => format!(
                    "{} {}",
                    name(c),
                    words[1..]
                        .iter()
                        .map(|v| format!("{v:#x}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
            });
        }
        let credits: Vec<String> = (0..dm::CREDIT_WORDS)
            .map(
                |i| match d.read32(w, self.tile, dm::credit_word(i) as u64) {
                    Ok(v) => format!("{v:#x}"),
                    Err(_) => "?".into(),
                },
            )
            .collect();
        format!(
            "list {running} ({n} entries{}) on tile ({}, {}): [{}]; credit words {credits:?}",
            if n > shown { ", the first 6 shown" } else { "" },
            self.tile.x(),
            self.tile.y(),
            entries.join("; ")
        )
    }

    /// The last list number queued and the last the mover finished: two reads, for a failure's
    /// report ([`crate::mesh::Mesh::diagnose`]), never on the normal path.
    pub fn queue_state<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<(u32, u32)> {
        let done = d.read32(w, self.tile, self.mover.at(dm::QUEUE_DONE))?;
        Ok((self.head, done))
    }

    /// A stalled tile's state, on stderr (`TT_STALL_DUMP=1`, a development switch read when a
    /// list times out): both movers' descriptor, queue and trace-progress words, the pair counters
    /// and NC's wait reasons (`tt_isa::dataflow`), the
    /// three roles' generation, acknowledgement, status and panic words, and the barrier words.
    /// What it shows: whether the tile waits in a pair, for its roles or at a barrier.
    fn dump_stall<T: Transport>(&self, d: &mut Device<T>, w: &Window) {
        let nc = dm::Mover::NC;
        let words = |d: &mut Device<T>, at: &[u64]| -> Vec<String> {
            at.iter()
                .map(|&a| match d.read32(w, self.tile, a) {
                    Ok(v) => format!("{v:#x}"),
                    Err(_) => "?".into(),
                })
                .collect()
        };
        let b = words(
            d,
            &[
                dm::SEQ,
                dm::DONE,
                dm::ERROR,
                dm::OP,
                dm::QUEUE_HEAD,
                dm::QUEUE_DONE,
                dm::TRACE_PROGRESS,
            ]
            .map(|o| self.mover.at(o)),
        );
        let n = words(
            d,
            &[
                dm::SEQ,
                dm::DONE,
                dm::ERROR,
                dm::OP,
                dm::L1_ADDR,
                dm::LEN,
                dm::TRACE_PROGRESS,
            ]
            .map(|o| nc.at(o)),
        );
        let flow = words(
            d,
            &(0..15)
                .map(|i| tt_isa::dataflow::INPUT + 4 * i)
                .collect::<Vec<_>>(),
        );
        use tt_isa::mailbox::role::Mailbox;
        let roles = words(
            d,
            &(0..3u32)
                .flat_map(|t| {
                    let m = Mailbox::of(t);
                    [m.generation(), m.ack(), m.status(), m.panic_code()]
                })
                .collect::<Vec<_>>(),
        );
        let barrier = words(
            d,
            &[
                dm::BARRIER_COUNTER,
                dm::BARRIER_POLL,
                dm::BARRIER_RET,
                dm::BARRIER_RELEASE,
            ],
        );
        eprintln!(
                "STALL tile {:?}: B [seq done error op qhead qdone progress] {b:?}; NC [seq done error op l1_addr len progress] {n:?}; \
                 dataflow [input2 output2 abort role_progress3 wait_reason5 transfer2] {flow:?}; \
                 roles [gen ack status panic]x3 {roles:?}; barrier [counter poll ret release] {barrier:?}",
                self.tile
            );
    }

    /// Where the queue stands: `None` once every list enqueued has finished, else the lists
    /// finished and the replay's chunks (`tt_isa::dm::TRACE_PROGRESS`), which move while it does;
    /// [`DmError::Queued`] if it stopped on a refusal. No wait.
    pub fn progress<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
    ) -> Result<Option<(u32, u32)>> {
        let done = self.refresh(d, w)?;
        if (done.wrapping_sub(self.head) as i32) >= 0 {
            return Ok(None);
        }
        let chunks = d.read32(w, self.tile, self.mover.at(dm::TRACE_PROGRESS))?;
        Ok(Some((done, chunks)))
    }

    /// Where this mover's queue error word is (`tt_isa::dm::QUEUE_ERROR`): another unit's wait
    /// reads it ([`DataMover::drain_watching`]).
    pub fn queue_error_at(&self) -> u64 {
        self.mover.at(dm::QUEUE_ERROR)
    }

    /// Wait for every list enqueued so far.
    pub fn drain<T: Transport>(&mut self, d: &mut Device<T>, w: &Window) -> Result<()> {
        self.wait_for(d, w, self.head)
    }

    /// Are lists enqueued and not yet seen finished?
    pub fn busy(&self) -> bool {
        !self.in_flight.is_empty()
    }

    /// Wait for the last descriptor submitted to finish, and report its error.
    /// Returns at once if nothing is outstanding.
    pub fn wait<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<()> {
        let started = Instant::now();
        let simulated = d.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let done = d.read32(w, self.tile, self.mover.at(dm::DONE))?;
            if done == self.seq {
                return match d.read32(w, self.tile, self.mover.at(dm::ERROR))? {
                    dm::error::NONE => Ok(()),
                    code => Err(DmError::Mover(code)),
                };
            }
            let expired = if simulated {
                ticks > 50_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(DmError::TimedOut {
                    seq: self.seq,
                    done,
                    stuck: String::new(),
                });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// Hold the mover's core in reset again.
    pub fn stop<T: Transport>(self, d: &mut Device<T>, w: &Window) -> Result<()> {
        d.set_core_reset(w, self.tile, self.mover.core, true)?;
        Ok(())
    }
}

/// The Ethernet tiles a mover may write and credit ([`DataMover::set_eth_writes`]): each by
/// its translated coordinate (`tt_isa::eth::EthTile::translated`), which only an enabled tile
/// of this chip's ARC set has, and only those whose E1 runs a ring. What in them is the card's
/// decode (the ring's TX slots and doorbell).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EthWrites {
    pub tiles: Vec<(u8, u8)>,
}

impl EthWrites {
    /// The translated coordinates of `tiles`; `None` if one has none (ttsim's E12 and E13).
    pub fn of(tiles: &[tt_isa::eth::EthTile]) -> Option<Self> {
        let tiles = tiles
            .iter()
            .map(|t| t.translated())
            .collect::<Option<Vec<_>>>()?;
        Some(EthWrites { tiles })
    }
}

/// Where a mover's [`op::WRITE_L1`] entries may write: into `window` of the L1 of one of `tiles`.
/// The card checks only that a destination could be a Tensix tile and lies in `DATA`; a coordinate
/// of a tile this chip does not have is a NoC access nothing answers, which hangs the NoC and can
/// take the host down (`docs/learnings/ttsim-divergence.md` row 35). So the host refuses every
/// `WRITE_L1` but those into the tiles its session runs on (each read off the chip's grid) and the
/// window it keeps for them (a capture's persistent region, `docs/completed-plans/planned-l1-residency.md`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct L1Writes {
    /// `(x, y)` as the session names its tiles.
    pub tiles: Vec<(u8, u8)>,
    /// Inside `tt_isa::l1::DATA`; empty refuses every write.
    pub window: std::ops::Range<u64>,
    /// Where an [`op::READ_L1`] may also read, beyond `window`: a holder's slots, which its
    /// readers copy (`crate::tile_op::reuse`), wherever the op's arena placed them. Inside
    /// `tt_isa::l1::LISTED`; empty admits reads only inside `window`. Reading moves nothing into
    /// the tile read, so a capture's narrower write window (planned residency) leaves it.
    pub reads: std::ops::Range<u64>,
}

impl L1Writes {
    /// Whether [`op::WRITE_L1`] or [`op::WRITE_L1_MCAST`] entry `e` writes inside the window of
    /// the tiles (one of them, or a rectangle all of whose tiles are), [`op::READ_L1`] entry
    /// `e` reads inside the window or the read window of one of them, or [`op::CREDIT`] entry
    /// `e` credits a word inside the window of one of them or of its [`tt_isa::dm::CREDITS`] (as
    /// a 16-byte [`op::WRITE_L1_MCAST`] may set one of those).
    pub fn admits(&self, e: [u32; 8]) -> bool {
        let (to, len) = if e[0] == op::CREDIT {
            (e[3] as u64, 4)
        } else {
            (e[3] as u64, e[5] as u64)
        };
        let ours = |x: u8, y: u8| self.tiles.contains(&(x, y));
        let tiles = match e[0] {
            op::WRITE_L1 | op::READ_L1 | op::CREDIT => u8::try_from(e[1])
                .ok()
                .zip(u8::try_from(e[2]).ok())
                .is_some_and(|(x, y)| ours(x, y)),
            op::WRITE_L1_MCAST => {
                let [x0, y0, x1, y1] = e[1].to_le_bytes();
                x0 <= x1 && y0 <= y1 && (y0..=y1).all(|y| (x0..=x1).all(|x| ours(x, y)))
            }
            _ => false,
        };
        // The op-level credit words are no op's L1 (`tt_isa::dm::CREDITS`): a credit to one of a
        // session tile's is admitted whatever the window, as is a multicast of one word's 16
        // bytes into them (a sender's ready count, `crate::tile_op::multicast`).
        let in_credits = to >= tt_isa::dm::CREDITS && to + len <= tt_isa::dm::CREDITS_END;
        let credits = in_credits
            && (e[0] == op::CREDIT || (e[0] == op::WRITE_L1_MCAST && len == 16 && to % 16 == 0));
        let inside = |w: &std::ops::Range<u64>| to >= w.start && to + len <= w.end;
        let read = e[0] == op::READ_L1 && inside(&self.reads);
        tiles && (credits || read || inside(&self.window))
    }
}

/// A shared packet's ownership rules, beyond what each entry's decode checks:
/// every credit names the header's capacity (the role scripts carry it too,
/// from the same header), and the writer section only writes -- to GDDR, or
/// to other tiles' L1 ([`op::WRITE_L1`], checked against the mover's
/// [`L1Writes`]) -- so NC stays on NoC #1: an NC read would share B's NoC #0
/// initiator. `entries` is the header, the reader section and the writer
/// section.
pub fn check_pair(entries: &[[u32; 8]]) -> std::result::Result<(), u32> {
    let header = entries.first().ok_or(dm::error::LENGTH)?;
    let capacity = header[3];
    let readers = header[1] as usize;
    if entries.len() != 1 + readers + header[2] as usize {
        return Err(dm::error::LENGTH);
    }
    let endpoint = |writer: bool| {
        if writer {
            Endpoint::Writer
        } else {
            Endpoint::Reader
        }
    };
    // One pass over entry heads: the sections were each checked entry by
    // entry already (`DataMover::check`), so a record is judged by its kind.
    let each = |section: &[[u32; 8]], writer: bool| -> std::result::Result<(), u32> {
        let mut index = 0;
        while index < section.len() {
            let head = section[index];
            if head[0] == op::LOOP {
                if writer {
                    return Err(dm::error::DIRECTION);
                }
                index += dm::loop_span(head).ok_or(dm::error::LENGTH)?;
                continue;
            }
            let count = record::len(head[0]);
            if count > 1 {
                // Only the L1 -> GDDR records may be the writer's.
                if writer && record::direction(head[0]) != Some(record::Direction::Write) {
                    return Err(dm::error::OP);
                }
            } else {
                match Entry::decode(u32::MAX, head)? {
                    // The reader holds the producer's credits (input,
                    // transfer) and the writer the consumer's (output,
                    // transfer), every one at the header's capacity.
                    Entry::Buffer {
                        stream,
                        action,
                        capacity: c,
                    } if c as u32 == capacity
                        && Channel::of(stream, c)
                            .is_some_and(|ch| ch.permits(endpoint(writer), action)) => {}
                    Entry::Buffer { .. } => return Err(dm::error::OP),
                    Entry::Move { descriptor, .. } if writer && descriptor.op == op::WRITE => {}
                    Entry::L1Write { .. } | Entry::L1Multicast { .. } if writer => {}
                    // A cross-core channel's credits, either way (`crate::channel`).
                    Entry::Credit { .. } | Entry::WaitCredit { .. } if writer => {}
                    Entry::CheckFlags { .. } | Entry::Compact(_) if writer => {}
                    _ if writer => return Err(dm::error::OP),
                    _ => {}
                }
            }
            index += count;
        }
        Ok(())
    };
    each(&entries[1..1 + readers], false)?;
    each(&entries[1 + readers..], true)
}

/// Split barriers from a mover's start (`tt_isa::dm::SPLIT_BARRIERS`): on (`docs/plans/inkling-loop.md`
/// P0, kept 2026-12-09: -2.73% one card, -2.64% two). A session turns them off only for gates
/// comparing the two (`Session::set_split_barriers`).
pub const SPLIT_BARRIERS_DEFAULT: bool = true;

#[cfg(test)]
mod l1_writes {
    use super::L1Writes;
    use tt_isa::dm::op;

    /// A read window admits reads only: a holder's slots may be copied from, never written,
    /// and a read outside both windows, or of a tile not the session's, is refused.
    #[test]
    fn the_read_window_admits_reads_and_no_writes() {
        let w = L1Writes {
            tiles: vec![(1, 2)],
            window: 0x9_0000..0xA_0000,
            reads: 0x2_0000..0x8_0000,
        };
        let read = |x, from, len| [op::READ_L1, x, 2, from, 0x3_0000, len, 0, 0];
        let write = |to, len| [op::WRITE_L1, 1, 2, to, 0x3_0000, len, 0, 0];
        assert!(
            w.admits(read(1, 0x2_0000, 0x1000)),
            "a read in the read window"
        );
        assert!(
            w.admits(read(1, 0x9_0000, 0x1000)),
            "a read in the write window"
        );
        assert!(
            !w.admits(read(1, 0x7_F000, 0x2000)),
            "a read past the read window"
        );
        assert!(
            !w.admits(read(1, 0x8_0000, 0x1000)),
            "a read between the windows"
        );
        assert!(
            !w.admits(read(3, 0x2_0000, 0x1000)),
            "a read of a tile not ours"
        );
        assert!(
            !w.admits(write(0x2_0000, 0x1000)),
            "a write in the read window"
        );
        assert!(
            w.admits(write(0x9_0000, 0x1000)),
            "a write in the write window"
        );
        let none = L1Writes { reads: 0..0, ..w };
        assert!(!none.admits(read(1, 0x2_0000, 0x1000)), "no read window");
    }
}

#[cfg(test)]
mod ring {
    use super::ring_room;
    use std::collections::VecDeque;
    use tt_isa::dm::LIST_MAX;

    /// Lists go after the newest, wrap to the start once the end is too
    /// near, never overlap a list in flight, and never cross the end.
    #[test]
    fn lists_fit_beside_what_is_in_flight() {
        let mut q = VecDeque::new();
        assert_eq!(ring_room(&q, 77, 10), Some(0), "empty: from the start");
        q.push_back((1, 0, 300));
        assert_eq!(ring_room(&q, 300, 200), Some(300));
        assert_eq!(
            ring_room(&q, 300, 213),
            None,
            "past the end, and nothing at the start"
        );
        q.push_back((2, 300, 200));
        q.pop_front(); // list 1 done: 0..300 free
        assert_eq!(ring_room(&q, 500, 100), Some(0), "wrapped");
        q.push_back((3, 0, 100));
        assert_eq!(ring_room(&q, 100, 200), Some(100), "up to the oldest");
        assert_eq!(ring_room(&q, 100, 201), None, "into the oldest");
        // A random soak: whatever is placed never overlaps what is in flight.
        let mut s = 12345u32;
        let (mut q, mut at, mut number) = (VecDeque::new(), 0u32, 0u32);
        for _ in 0..10_000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = 1 + (s >> 8) % 200;
            if s % 3 == 0 && !q.is_empty() {
                q.pop_front();
                continue;
            }
            if let Some(first) = ring_room(&q, at, n) {
                assert!(first + n <= LIST_MAX);
                for &(_, f, len) in &q {
                    assert!(
                        first + n <= f || f + len <= first,
                        "{first}+{n} over {f}+{len}"
                    );
                }
                number += 1;
                q.push_back((number, first, n));
                at = first + n;
            } else {
                q.pop_front();
            }
        }
    }
}

#[cfg(test)]
mod program_restore {
    use super::{check_program_restore, DmError};
    use tt_isa::dm::{self, op, Mover};
    use tt_isa::l1::{DATA, PROGRAM_CACHE};

    const USABLE: u32 = 0xff;

    fn read(l1: u64, len: u32) -> [u32; 8] {
        // GDDR offset with the L1 address's 64-byte residue, as the session stores it.
        [
            op::READ,
            0,
            0,
            0x10_0000 + (l1 % 64) as u32,
            l1 as u32,
            len,
            0,
            0,
        ]
    }

    fn code(r: Result<(), DmError>) -> u32 {
        match r {
            Ok(()) => dm::error::NONE,
            Err(DmError::Invalid(c)) => c,
            Err(e) => panic!("{e:?}"),
        }
    }

    #[test]
    fn a_read_into_the_program_cache_passes() {
        let at = PROGRAM_CACHE.base + 0x40;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[read(at, 4096)])),
            0
        );
        let last = PROGRAM_CACHE.end - 64;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[read(last, 64)])),
            0
        );
    }

    #[test]
    fn anything_else_is_refused() {
        let at = PROGRAM_CACHE.base + 0x40;
        // Out of the cache: the arena, a range that starts in it and runs below, and past L1.
        for e in [read(DATA.base, 4096), read(PROGRAM_CACHE.base - 64, 128)] {
            assert_eq!(
                code(check_program_restore(Mover::B, USABLE, &[e])),
                dm::error::RANGE,
                "{e:x?}"
            );
        }
        assert_ne!(
            code(check_program_restore(
                Mover::B,
                USABLE,
                &[read(PROGRAM_CACHE.end - 64, 128)]
            )),
            dm::error::NONE
        );
        // Not a plain read.
        let mut w = read(at, 64);
        w[0] = op::WRITE;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[w])),
            dm::error::OP
        );
        // On NC, which only writes.
        assert_eq!(
            code(check_program_restore(Mover::NC, USABLE, &[read(at, 64)])),
            dm::error::DIRECTION
        );
        // A misaligned GDDR offset, an empty list and one too long.
        let mut m = read(at, 64);
        m[3] += 16;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[m])),
            dm::error::ALIGNMENT
        );
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[])),
            dm::error::LENGTH
        );
        let long = vec![read(at, 64); dm::LIST_MAX as usize + 1];
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &long)),
            dm::error::LENGTH
        );
    }
}
