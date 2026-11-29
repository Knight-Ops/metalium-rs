//! Moving data between chips over Ethernet.
//!
//! A [`Link`] is a pair of cabled Ethernet tiles, one on each of two chips. A
//! [`Mover`] is the `eth_e1` image (`tt_isa::eth::mover`) running on E1 at both
//! ends of it. With one, a buffer in a Tensix tile of one chip reaches a Tensix
//! tile of the other with no host access to the second chip: the sender pulls
//! it over the NoC, TT-link carries it, the receiver checks it against the
//! record's checksum and pushes it over its own NoC, then acknowledges. The host
//! waits for that acknowledgement on the *sending* chip.

use std::time::{Duration, Instant};

use tt_device::core_control::CYCLES_PER_POLL;
use tt_device::{Device, Transport, TransportError, Window};
use tt_isa::eth::{mover, EthTile, Ethernet};
use tt_isa::mailbox::status;
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{Noc0, NocCoord};

/// Why a link operation did not complete.
#[derive(Debug)]
pub enum LinkError {
    Transport(TransportError),
    /// The two chips name no cabled pair of tiles, or not the one asked for.
    NoLink(&'static str),
    /// A request the mover would refuse, refused here first.
    Invalid(&'static str),
    /// The mover reported [`mover::ERROR`].
    Mover {
        code: u32,
    },
    /// No acknowledgement within the deadline. The link may have dropped.
    TimedOut {
        seq: u32,
        acked: u32,
    },
    /// E1 did not reach its prologue.
    NotStarted,
}

impl From<TransportError> for LinkError {
    fn from(e: TransportError) -> Self {
        LinkError::Transport(e)
    }
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LinkError::Transport(e) => write!(f, "{e}"),
            LinkError::NoLink(why) => write!(f, "no link: {why}"),
            LinkError::Invalid(why) => write!(f, "refused: {why}"),
            LinkError::Mover { code } => write!(f, "the E1 mover gave up with code {code}"),
            LinkError::TimedOut { seq, acked } => {
                write!(
                    f,
                    "transfer {seq} was not acknowledged (last acknowledged: {acked})"
                )
            }
            LinkError::NotStarted => write!(f, "E1 did not start"),
        }
    }
}

impl std::error::Error for LinkError {}

pub type Result<T> = std::result::Result<T, LinkError>;

/// One step an E1 mover recorded ([`mover::event`]), for send or record
/// `seq`, at `cycles` of that E1's own 32-bit counter -- which wraps, so
/// spans are `b.cycles.wrapping_sub(a.cycles)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EthEvent {
    pub event: u32,
    pub seq: u32,
    pub cycles: u32,
}

/// A cabled pair: `a` is a tile of the first chip, `b` of the second.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Link {
    pub a: EthTile,
    pub b: EthTile,
}

/// Every cabled pair between two chips, read from the chips.
///
/// A tile on `a` and one on `b` are a pair when each is Up and each names the
/// other's MAC as its partner (the base firmware's chip-info exchange). Both
/// directions are required, so a tile whose exchange is stale cannot pair.
pub fn discover<T: Transport, U: Transport>(
    a: &mut Device<T>,
    wa: &Window,
    ga: &Ethernet,
    b: &mut Device<U>,
    wb: &Window,
    gb: &Ethernet,
) -> Result<Vec<Link>> {
    let mut theirs = Vec::new();
    for t in gb.tiles().filter_map(|x| gb.tile(x)) {
        let s = b.eth_link_state(wb, t)?;
        if s.is_up() {
            theirs.push((t, s));
        }
    }
    let mut links = Vec::new();
    for t in ga.tiles().filter_map(|x| ga.tile(x)) {
        let s = a.eth_link_state(wa, t)?;
        if !s.is_up() {
            continue;
        }
        if let Some((u, _)) = theirs
            .iter()
            .find(|(_, o)| Some(o.own_mac) == s.peer_mac && o.peer_mac == Some(s.own_mac))
        {
            links.push(Link { a: t, b: *u });
        }
    }
    Ok(links)
}

/// Where data comes from on the sending chip.
#[derive(Copy, Clone, Debug)]
pub enum Source {
    /// A Tensix tile's L1.
    Tensix(NocCoord<Noc0>, u32),
    /// A checked DRAM range; NoC pulls it directly into E1's send buffer.
    Dram(tt_isa::dram::DramRange),
    /// The sender's staging buffer, as the host left it ([`Mover::stage`]).
    Staged,
}

/// Where data goes on the receiving chip.
#[derive(Copy, Clone, Debug)]
pub enum Dest {
    Tensix(NocCoord<Noc0>, u32),
    /// A checked DRAM range on the receiving chip.
    Dram(tt_isa::dram::DramRange),
    /// Left in the receiver's landing buffer ([`mover::RX_LAND`]).
    Landed,
}

/// Which end sends.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Dir {
    AToB,
    BToA,
}

/// What a queue transfer's receiver adds one to once the data is written
/// ([`mover::queue`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Signal {
    None,
    /// A credit word (`tt_isa::dm::credit_addr`) in a Tensix tile's L1 on the
    /// receiving chip, by a NoC atomic increment: what a consumer's
    /// `dm::op::WAIT_CREDIT` waits on.
    Tensix(NocCoord<Noc0>, u32),
    /// The doorbell ([`mover::queue::READY`]) of another Ethernet tile's E1
    /// on the receiving chip: a chain of queues with nothing else in the loop.
    Ethernet(EthTile),
    /// The receiving E1's own doorbell.
    PartnerReady,
}

/// What a queue's sends wait for ([`mover::queue`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Doorbell {
    /// The sending E1's own [`mover::queue::READY`], rung by the host
    /// ([`Mover::ring`]) or by a [`Signal::PartnerReady`] or
    /// [`Signal::Ethernet`].
    Ready,
    /// A credit word in a Tensix tile's L1 on the sending chip, which E1
    /// reads over the NoC: rung by the producing card's movers
    /// (`dm::op::CREDIT`), with no host in the loop.
    Tensix(NocCoord<Noc0>, u32),
}

/// One entry of a queue.
#[derive(Copy, Clone, Debug)]
pub struct Transfer {
    pub src: Source,
    pub dst: Dest,
    pub len: u32,
    pub signal: Signal,
}

/// One piece of a vectored entry ([`Entry::Pieces`]): GDDR or Tensix L1 on
/// each side (never the staging or landing buffer).
#[derive(Copy, Clone, Debug)]
pub struct Piece {
    pub src: Source,
    pub dst: Dest,
    pub len: u32,
}

/// An entry of a queue: one transfer, or many pieces gathered into one send
/// and scattered on arrival, with one acknowledgement and one signal
/// (`mover::queue::VECTORED`).
#[derive(Clone, Debug)]
pub enum Entry {
    One(Transfer),
    Pieces { pieces: Vec<Piece>, signal: Signal },
}

impl From<Transfer> for Entry {
    fn from(t: Transfer) -> Self {
        Entry::One(t)
    }
}

/// The stage offsets of `pieces`, in order, each 16-aligned and, for a GDDR
/// source, congruent with it mod 64; and the bytes the data takes.
fn stage_offsets(pieces: &[Piece]) -> (Vec<u32>, u32) {
    let mut at = 0u32;
    let mut offs = Vec::with_capacity(pieces.len());
    for p in pieces {
        let mut off = at.next_multiple_of(16);
        if let Source::Dram(r) = p.src {
            let want = (r.offset() % 64) as u32;
            off += (want + 64 - off % 64) % 64;
        }
        offs.push(off);
        at = off + p.len;
    }
    (offs, at.next_multiple_of(16))
}

/// The bytes a vectored entry stages: its data and its pieces.
pub fn vectored_bytes(pieces: &[Piece]) -> u64 {
    u64::from(stage_offsets(pieces).1) + pieces.len() as u64 * mover::queue::PIECE_BYTES
}

/// What one end of a mover reports in its mailbox, read in one go: for
/// telling which end of a stalled exchange stopped, and why
/// ([`Mover::state`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EndState {
    /// The loop's counter: two reads apart that differ, the end is running.
    pub heartbeat: u32,
    pub error: u32,
    pub sent: u32,
    pub acked: u32,
    /// The last acknowledgement word the partner wrote.
    pub ack_word: u32,
    pub received: u32,
    /// Words 0 and 7 of the last record that landed (equal once it is whole).
    pub inbox: [u32; 2],
    pub queue_len: u32,
    pub issued: u32,
    pub limit: u32,
    pub ready: u32,
    pub signalled: u32,
    /// The step the loop is in (`mover::event`; 0 between steps).
    pub phase: u32,
    /// Requests outstanding when a NoC wait gave up (`mover::error::NOC`).
    pub noc_stuck: u32,
    /// The last signal's returned old value, the signals whose old value was
    /// not the last plus one, and the first such `[previous, returned]`.
    pub last_old: u32,
    pub anomalies: u32,
    pub anomaly: [u32; 2],
}

/// An Ethernet tile's NoC #0 interface, read from outside (`NoC/MemoryMap.md`,
/// `Counters.md`): what E1 cannot report once its loop has stopped, and what
/// E0's base firmware does on the same NIU ([`Mover::niu`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NiuState {
    /// `NIU_MST_REQS_OUTSTANDING_ID(i)`, every transaction ID (E1 uses 1).
    pub outstanding: [u8; 16],
    /// The first sixteen counters (`NIU_BASE + 0x200`): atomic responses,
    /// write acknowledgements, read responses and the rest, each wrapping.
    pub counters: [u32; 16],
    /// Each request initiator's `NOC_CMD_CTRL` (bit 0: a request not yet
    /// taken).
    pub cmd_ctrl: [u32; 4],
    /// Initiator 0's target address (low), return address (low), control and
    /// `NOC_AT_LEN_BE`: the last request written through it, by whichever core.
    pub initiator0: [u32; 4],
}

/// Base firmware's view of an Ethernet tile's link, and its TX queue 2 (the
/// one E1 sends on), read from outside ([`Mover::link_health`]):
/// tt-metal-ethernet-review H2 (retrains, flaps) and H3 (a TX command that
/// never ends). Field offsets from tt-metal's Blackhole `eth_fw_api.h`
/// (`eth_live_status_t` at `BOOT_RESULTS + 512` = `0x7CE00`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkHealth {
    pub retrain_count: u32,
    pub rx_link_up: u32,
    pub link_flap_count: u32,
    pub link_poll_alive_count: u32,
    /// Low words of the cumulative counters: received frames dropped,
    /// corrected and uncorrected codewords, TXQ2 resends, RXQ2 drops.
    pub frames_rxd_dropped: u32,
    pub corr_cw: u32,
    pub uncorr_cw: u32,
    pub txq2_resend: u32,
    pub rxq2_drop: u32,
    /// The PCS status register (`0xFFB9_800C`, `is_link_up`'s).
    pub pcs_status: u32,
    /// TXQ2's first sixteen registers (`CTRL`, `CMD`, `STATUS`, ...).
    pub txq2: [u32; 16],
}

/// The mover running on both ends of a link.
pub struct Mover {
    link: Link,
    seq: [u32; 2],
    /// Whether each direction's end has a queue loaded (queue mode and
    /// host-posted sends do not mix in one start).
    queued: [bool; 2],
    /// The NoC both ends issue on (`mover::queue::NOC`).
    niu: Niu,
    deadline: Duration,
}

/// `(x, y, addr)` of a send's source on the sending chip, as the mover takes it.
fn source_words(src: Source, len: u32, niu: Niu) -> Result<(u32, u32, u32)> {
    Ok(match src {
        Source::Tensix(c, addr) => (c.x() as u32, c.y() as u32, addr),
        Source::Dram(range) => {
            if range.len() != u64::from(len) || range.offset() % 64 != 0 {
                return Err(LinkError::Invalid("DRAM source length/alignment"));
            }
            dram_words(range, niu)
        }
        Source::Staged => (mover::NO_TILE, 0, 0),
    })
}

/// `(x, y, addr)` of a send's destination on the receiving chip.
fn dest_words(dst: Dest, len: u32, niu: Niu) -> Result<(u32, u32, u32)> {
    Ok(match dst {
        Dest::Tensix(c, addr) => (c.x() as u32, c.y() as u32, addr),
        Dest::Dram(range) => {
            if range.len() != u64::from(len) {
                return Err(LinkError::Invalid("DRAM destination length"));
            }
            dram_words(range, niu)
        }
        Dest::Landed => (mover::NO_TILE, 0, 0),
    })
}

/// A GDDR range's endpoint for E1 on `niu`: only a port `niu` owns
/// (`DramChannel::endpoint` refuses the others: one endpoint fed by both NoCs is
/// the SYS-1419 hang), so on NoC #1 the channel's one NoC #1 port.
fn dram_words(range: tt_isa::dram::DramRange, niu: Niu) -> (u32, u32, u32) {
    let c = (0..tt_isa::dram::PORTS)
        .find_map(|port| range.channel().endpoint(niu, port))
        .expect("an endpoint the NoC owns");
    (c.x() as u32, c.y() as u32, range.offset() as u32)
}

fn check_lengths(len: u32, sa: u32, da: u32) -> Result<()> {
    if len == 0 || len % 16 != 0 || len > mover::MAX_LEN {
        return Err(LinkError::Invalid(
            "length must be a nonzero multiple of 16, at most MAX_LEN",
        ));
    }
    if sa % 16 != 0 || da % 16 != 0 {
        return Err(LinkError::Invalid(
            "Tensix addresses must be 16-byte aligned",
        ));
    }
    Ok(())
}

/// A credit word in a Tensix tile, as `dm::op::CREDIT` and `WAIT_CREDIT` take it.
fn check_credit_word(c: NocCoord<Noc0>, addr: u32) -> Result<()> {
    if !tt_isa::noc::grid::is_tensix_geometry(c.x(), c.y()) {
        return Err(LinkError::Invalid("not a Tensix tile's coordinate"));
    }
    if !tt_isa::dm::credit_addr(addr) {
        return Err(LinkError::Invalid(
            "not a credit word (tt_isa::dm::credit_addr)",
        ));
    }
    Ok(())
}

/// Record words 5 and 6 for `signal`.
fn signal_words(signal: Signal, niu: Niu) -> Result<(u32, u32)> {
    Ok(match signal {
        Signal::None => (0, 0),
        Signal::Tensix(c, addr) => {
            check_credit_word(c, addr)?;
            (mover::signal_word(c.x(), c.y()), addr)
        }
        Signal::Ethernet(_) if niu == Niu::Noc1 => {
            return Err(LinkError::Invalid(
                "an Ethernet tile's NoC #1 coordinate is not established: Signal::Ethernet is NoC #0 only",
            ))
        }
        Signal::Ethernet(t) => {
            let c = t.coord();
            (mover::signal_word(c.x(), c.y()), mover::queue::READY as u32)
        }
        Signal::PartnerReady => (
            mover::SIGNAL_VALID | mover::SIGNAL_SELF,
            mover::queue::READY as u32,
        ),
    })
}

/// The bytes of the mover's mailbox the host zeroes before start, so a record
/// or sequence number from a previous run cannot be mistaken for a new one.
const MAILBOX_SPAN: usize = (mover::queue::END - tt_isa::eth::MAILBOX_BASE) as usize;

fn start_end<T: Transport>(
    d: &mut Device<T>,
    w: &Window,
    t: EthTile,
    image: &[u8],
    niu: Niu,
) -> Result<()> {
    park_quiesced(d, w, t)?;
    let mut mb = vec![0u8; MAILBOX_SPAN];
    let put = |mb: &mut Vec<u8>, addr: u64, v: u32| {
        let i = (addr - tt_isa::eth::MAILBOX_BASE) as usize;
        mb[i..i + 4].copy_from_slice(&v.to_le_bytes());
    };
    let c = t.coord();
    put(&mut mb, mover::MY_X, c.x() as u32);
    put(&mut mb, mover::MY_Y, c.y() as u32);
    put(
        &mut mb,
        mover::LANDING_WAIT,
        u32::from(!d.transport().is_simulated()),
    );
    put(&mut mb, mover::queue::NOC, u32::from(niu == Niu::Noc1));
    d.eth_write(w, t, tt_isa::eth::MAILBOX_BASE, &mb)?;
    d.load_and_start_e1(w, t, image)?;
    match d.wait_for_e1_status(w, t, 400_000, |s| s == status::RUNNING)? {
        Ok(_) => Ok(()),
        Err(_) => Err(LinkError::NotStarted),
    }
}

/// Hold E1 at `t` in reset with no NoC request in flight: ask its loop to
/// quiesce (`mover::queue::QUIESCE`), wait (bounded) for its acknowledgement,
/// then park it. Returns whether it acknowledged: an E1 already parked, or
/// running an image without the handshake, does not, and is parked anyway --
/// as before, which is what risked a request across the reset.
pub fn park_quiesced<T: Transport>(d: &mut Device<T>, w: &Window, t: EthTile) -> Result<bool> {
    let c = t.coord();
    // An earlier acknowledgement stays in L1: clear it (and land the clear)
    // before asking, or a parked E1 would seem to answer.
    d.write32(w, c, mover::queue::QUIESCED, 0)?;
    let _ = d.read32(w, c, mover::queue::QUIESCED)?;
    d.write32(w, c, mover::queue::QUIESCE, 1)?;
    let simulated = d.transport().is_simulated();
    let started = Instant::now();
    let mut ticks = 0u64;
    let acked = loop {
        if d.read32(w, c, mover::queue::QUIESCED)? != 0 {
            break true;
        }
        let expired = if simulated {
            ticks > 200_000
        } else {
            started.elapsed() > Duration::from_millis(5)
        };
        if expired {
            break false;
        }
        d.tick(CYCLES_PER_POLL);
        ticks += CYCLES_PER_POLL as u64;
    };
    d.park_e1(w, t)?;
    Ok(acked)
}

impl Mover {
    /// Start `image` (the `eth_e1` mover) on E1 at both ends of `link`,
    /// issuing every NoC request on NoC #1 ([`Mover::start_on`]).
    #[allow(clippy::too_many_arguments)]
    pub fn start<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
    ) -> Result<Self> {
        Self::start_on(a, wa, b, wb, link, image, Niu::Noc1)
    }

    /// [`Mover::start`], both ends issuing every NoC request on `niu`.
    ///
    /// **NoC #1 on silicon, always.** Base firmware on E0 uses NoC #0
    /// continuously, through the same command-buffer numbers (tt-metal
    /// `active_erisc.cc:239-244`; this repo's `silicon_probe_eth_hang`, runs
    /// `1795964913`-`1795965347`): an E1 on NoC #0 had a request never
    /// complete in 3 of 3 runs and lost atomic additions, and one run took a
    /// link's base firmware down with it; on NoC #1, 40 of 40 processes clean.
    /// So `Niu::Noc0` is refused on silicon by name; ttsim, which runs no base
    /// firmware, keeps it for the gates of [`Signal::Ethernet`] (NoC #0 only:
    /// an Ethernet tile's NoC #1 coordinate is not established). On NoC #1,
    /// GDDR is reached only through each channel's NoC #1 port.
    #[allow(clippy::too_many_arguments)]
    pub fn start_on<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        niu: Niu,
    ) -> Result<Self> {
        if niu == Niu::Noc0 && !(a.transport().is_simulated() && b.transport().is_simulated()) {
            return Err(LinkError::Invalid(
                "E1 on NoC #0 collides with base firmware on E0 (tensor-parallelism.md, H1): \
                 silicon E1s issue on NoC #1 only",
            ));
        }
        Self::start_unchecked(a, wa, b, wb, link, image, niu)
    }

    /// [`Mover::start_on`] without the NoC #0 refusal: **only**
    /// `silicon_probe_eth_hang`'s named negative controls, which reproduce
    /// H1's failure on purpose. Anything else on NoC #0 on silicon risks a
    /// hung E1 and a base firmware that drops its link (reset the cards after).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn start_noc0_negative_control<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
    ) -> Result<Self> {
        Self::start_unchecked(a, wa, b, wb, link, image, Niu::Noc0)
    }

    #[allow(clippy::too_many_arguments)]
    fn start_unchecked<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        niu: Niu,
    ) -> Result<Self> {
        start_end(a, wa, link.a, image, niu)?;
        start_end(b, wb, link.b, image, niu)?;
        Ok(Mover {
            link,
            seq: [0, 0],
            queued: [false, false],
            niu,
            deadline: Duration::from_secs(2),
        })
    }

    pub fn link(&self) -> Link {
        self.link
    }

    fn end(&self, dir: Dir) -> (EthTile, usize) {
        match dir {
            Dir::AToB => (self.link.a, 0),
            Dir::BToA => (self.link.b, 1),
        }
    }

    /// Write `data` into the sending end's staging buffer, for [`Source::Staged`].
    pub fn stage<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        data: &[u8],
    ) -> Result<()> {
        if data.len() > mover::MAX_LEN as usize {
            return Err(LinkError::Invalid("more than one transfer's worth"));
        }
        let t = self.end(dir).0;
        // Host writes are posted: without a read back, E1 can be told to send
        // before the last of them has landed, and would send stale bytes. This
        // is the silicon hazard `silicon_eth_bench::raw_no_receiver_polling`
        // measured (57 of 480 transfers with a late tail, 0 of 480 fenced).
        d.eth_write_fenced(w, t, mover::TX_STAGE, data)?;
        Ok(())
    }

    /// Read `out.len()` bytes of the receiving end's landing buffer.
    pub fn landed<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        out: &mut [u8],
    ) -> Result<()> {
        let to = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        d.eth_read(w, to, mover::RX_LAND, out)?;
        Ok(())
    }

    /// Move `len` bytes from `src` on the sending chip to `dst` on the other,
    /// and wait for the receiver's acknowledgement -- which arrives on the
    /// sending chip, so `d` is the only device this touches.
    pub fn send<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        src: Source,
        dst: Dest,
        len: u32,
    ) -> Result<()> {
        let seq = self.post(d, w, dir, src, dst, len)?;
        self.wait(d, w, dir, seq)
    }

    /// [`Mover::wait`] for `seq`, the last [`Mover::post`] in `dir`.
    pub fn wait<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        seq: u32,
    ) -> Result<()> {
        self.wait_acked(d, w, self.end(dir).0, seq)
    }

    /// The first half of [`Mover::send`]: hand the sender its descriptor and
    /// return the sequence number to [`Mover::wait`] for, without waiting.
    /// The sender takes one transfer at a time: wait for this one before the
    /// next post in the same direction. Between the two, the host is free to
    /// post on another link, or the other direction.
    pub fn post<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        src: Source,
        dst: Dest,
        len: u32,
    ) -> Result<u32> {
        let (tile, i) = self.end(dir);
        if self.queued[i] {
            return Err(LinkError::Invalid(
                "this end runs a queue: host-posted sends do not mix with it",
            ));
        }
        let (sx, sy, sa) = source_words(src, len, self.niu)?;
        let (dx, dy, da) = dest_words(dst, len, self.niu)?;
        check_lengths(len, sa, da)?;
        self.seq[i] = self.seq[i].wrapping_add(1).max(1);
        let seq = self.seq[i];
        let c = tile.coord();
        for (addr, v) in [
            (mover::SEND_SRC_X, sx),
            (mover::SEND_SRC_Y, sy),
            (mover::SEND_SRC_ADDR, sa),
            (mover::SEND_LEN, len),
            (mover::SEND_DST_X, dx),
            (mover::SEND_DST_Y, dy),
            (mover::SEND_DST_ADDR, da),
            (mover::SEND_SEQ, seq),
        ] {
            d.write32(w, c, addr, v)?;
        }
        Ok(seq)
    }

    /// Load `list` into the sending end of `dir` and turn queue mode on
    /// ([`mover::queue`]): the next transfer this end sends is the list's
    /// first entry, and transfer `n` goes once `doorbell` reaches `n` and every
    /// earlier send is acknowledged. `limit`, when nonzero, is the last
    /// transfer to send. Returns [`mover::queue::ISSUED`], the count the
    /// list starts after: its first entry goes once the doorbell passes it.
    ///
    /// Never after a host-posted send in that direction. A list may be
    /// reloaded only while the end is idle -- its old doorbell not ahead of
    /// what it has sent -- so nothing pending is dropped or sent from the wrong
    /// list. A new doorbell already past it sends from the new list at once:
    /// that is how a chain whose doorbells are also its arrival words starts
    /// (set each word, then load), since a host write to a word an E1 adds to
    /// can overwrite an addition in flight (`silicon_bench_eth_hop`'s
    /// `exchange`, run `1795962449`). Every entry is checked here, so the mover
    /// is never handed one it would refuse.
    pub fn load_queue<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        list: &[Transfer],
        limit: u32,
    ) -> Result<u32> {
        let entries: Vec<Entry> = list.iter().map(|&t| Entry::One(t)).collect();
        self.load_entries(d, w, dir, doorbell, &entries, limit)
    }

    /// [`Mover::load_queue`] for a list that may hold vectored entries
    /// ([`Entry::Pieces`]), whose pieces are laid from the first of
    /// `mover::queue::PIECES`.
    pub fn load_entries<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        list: &[Entry],
        limit: u32,
    ) -> Result<u32> {
        let (tile, i) = self.end(dir);
        if self.seq[i] != 0 {
            return Err(LinkError::Invalid(
                "a queue never follows a host-posted send in its direction",
            ));
        }
        if list.is_empty() || list.len() > mover::queue::MAX as usize {
            return Err(LinkError::Invalid("a queue holds 1..=queue::MAX transfers"));
        }
        let mut bytes = Vec::with_capacity(list.len() * mover::queue::ENTRY_BYTES as usize);
        let mut pieces: Vec<u8> = Vec::new();
        let mut n_pieces = 0u32;
        for e in list {
            let words = match e {
                Entry::One(t) => {
                    let (sx, sy, sa) = source_words(t.src, t.len, self.niu)?;
                    let (dx, dy, da) = dest_words(t.dst, t.len, self.niu)?;
                    check_lengths(t.len, sa, da)?;
                    let (sig, sig_addr) = signal_words(t.signal, self.niu)?;
                    [
                        mover::queue::xy(sx as u8, sy as u8),
                        sa,
                        mover::queue::xy(dx as u8, dy as u8),
                        da,
                        t.len,
                        sig,
                        sig_addr,
                        0,
                    ]
                }
                Entry::Pieces { pieces: ps, signal } => {
                    if ps.is_empty() {
                        return Err(LinkError::Invalid("a vectored entry with no pieces"));
                    }
                    if vectored_bytes(ps) > u64::from(mover::MAX_LEN) {
                        return Err(LinkError::Invalid(
                            "a vectored entry's data and pieces exceed one transfer",
                        ));
                    }
                    let (offs, data) = stage_offsets(ps);
                    let first = n_pieces;
                    for (p, off) in ps.iter().zip(offs) {
                        if matches!(p.src, Source::Staged) || matches!(p.dst, Dest::Landed) {
                            return Err(LinkError::Invalid(
                                "a piece names the staging or landing buffer",
                            ));
                        }
                        let (sx, sy, sa) = source_words(p.src, p.len, self.niu)?;
                        let (dx, dy, da) = dest_words(p.dst, p.len, self.niu)?;
                        check_lengths(p.len, sa, da)?;
                        for v in [
                            mover::queue::xy(sx as u8, sy as u8),
                            sa,
                            off,
                            p.len,
                            mover::queue::xy(dx as u8, dy as u8),
                            da,
                            0,
                            0,
                        ] {
                            pieces.extend_from_slice(&v.to_le_bytes());
                        }
                        n_pieces += 1;
                    }
                    if n_pieces > mover::queue::PIECES_MAX {
                        return Err(LinkError::Invalid("more pieces than queue::PIECES_MAX"));
                    }
                    let (sig, sig_addr) = signal_words(*signal, self.niu)?;
                    let v = mover::queue::xy(mover::queue::VECTORED as u8, 0);
                    [v, first, v, ps.len() as u32, data, sig, sig_addr, 0]
                }
            };
            for v in words {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let (bx, by, baddr) = match doorbell {
            Doorbell::Ready => (mover::NO_TILE, 0, 0),
            Doorbell::Tensix(c, addr) => {
                check_credit_word(c, addr)?;
                (c.x() as u32, c.y() as u32, addr)
            }
        };
        let c = tile.coord();
        let issued = d.read32(w, c, mover::queue::ISSUED)?;
        let ahead = |v: u32| (v.wrapping_sub(issued) as i32) > 0;
        if self.queued[i] {
            let old = self.doorbell_value(d, w, c)?;
            if ahead(old) {
                return Err(LinkError::Invalid(
                    "the queue still has transfers to send: reload only when idle",
                ));
            }
            d.write32(w, c, mover::queue::LEN, 0)?;
            let _ = d.read32(w, c, mover::queue::LEN)?;
        }
        // The local doorbell is raised to what has been sent, never lowered:
        // a count the host set before the load (fenced, while nothing can add
        // to it) stays, as a Tensix doorbell's does.
        let ready = {
            let r = d.read32(w, c, mover::queue::READY)?;
            if ahead(r) {
                r
            } else {
                issued
            }
        };
        d.eth_write_fenced(w, tile, mover::queue::LIST, &bytes)?;
        if !pieces.is_empty() {
            d.eth_write_fenced(w, tile, mover::queue::PIECES, &pieces)?;
        }
        for (addr, v) in [
            (mover::queue::DOORBELL_X, bx),
            (mover::queue::DOORBELL_Y, by),
            (mover::queue::DOORBELL_ADDR, baddr),
            (mover::queue::LIMIT, limit),
            (mover::queue::READY, ready),
            (mover::queue::BASE, issued),
        ] {
            d.write32(w, c, addr, v)?;
        }
        // Posted: every word above must have landed before E1 sees `LEN`.
        let _ = d.read32(w, c, mover::queue::BASE)?;
        d.write32(w, c, mover::queue::LEN, list.len() as u32)?;
        let _ = d.read32(w, c, mover::queue::LEN)?;
        self.queued[i] = true;
        Ok(issued)
    }

    /// The doorbell an end's queue is configured with, read now.
    fn doorbell_value<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        c: NocCoord<Noc0>,
    ) -> Result<u32> {
        let x = d.read32(w, c, mover::queue::DOORBELL_X)?;
        if x == mover::NO_TILE {
            return Ok(d.read32(w, c, mover::queue::READY)?);
        }
        let y = d.read32(w, c, mover::queue::DOORBELL_Y)?;
        let addr = d.read32(w, c, mover::queue::DOORBELL_ADDR)?;
        let at = NocCoord::<Noc0>::new(x as u8, y as u8)
            .ok_or(LinkError::Invalid("the configured doorbell's coordinate"))?;
        Ok(d.read32(w, at, u64::from(addr))?)
    }

    /// Set the sending end's local doorbell ([`Doorbell::Ready`]) to `count`:
    /// transfers up to `count` may go.
    pub fn ring<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        count: u32,
    ) -> Result<()> {
        let c = self.end(dir).0.coord();
        d.write32(w, c, mover::queue::READY, count)?;
        Ok(())
    }

    /// Move the sending end's bound ([`mover::queue::LIMIT`]).
    pub fn set_queue_limit<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        limit: u32,
    ) -> Result<()> {
        let c = self.end(dir).0.coord();
        d.write32(w, c, mover::queue::LIMIT, limit)?;
        Ok(())
    }

    /// Transfers the sending end of `dir` has sent from its queue.
    pub fn queue_issued<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
    ) -> Result<u32> {
        Ok(d.read32(w, self.end(dir).0.coord(), mover::queue::ISSUED)?)
    }

    /// Wait until the word at `addr` in `end`'s L1 or mailbox (on the chip `d`
    /// opens) reaches `target`, compared modulo 2^32, reporting a mover error
    /// at `end` rather than waiting past the deadline.
    pub fn wait_word<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
        at: NocCoord<Noc0>,
        addr: u64,
        target: u32,
    ) -> Result<u32> {
        let started = Instant::now();
        let simulated = d.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let v = d.read32(w, at, addr)?;
            if (v.wrapping_sub(target) as i32) >= 0 {
                return Ok(v);
            }
            let code = d.read32(w, end.coord(), mover::ERROR)?;
            if code != 0 {
                return Err(LinkError::Mover { code });
            }
            let expired = if simulated {
                ticks > 20_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(LinkError::TimedOut {
                    seq: target,
                    acked: v,
                });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// `tile`'s NoC #0 interface registers ([`NiuState`]). Reads only, of
    /// read-only counters and of initiator registers; never a write. Refused on
    /// ttsim, which does not model them.
    pub fn niu<T: Transport>(d: &mut Device<T>, w: &Window, tile: EthTile) -> Result<NiuState> {
        Self::niu_at(d, w, tile, tt_isa::noc::niu::NOC0_BASE)
    }

    /// `tile`'s NoC #1 interface, as [`Mover::niu`] reads NoC #0's.
    pub fn niu1<T: Transport>(d: &mut Device<T>, w: &Window, tile: EthTile) -> Result<NiuState> {
        Self::niu_at(d, w, tile, tt_isa::noc::niu::NOC1_BASE)
    }

    fn niu_at<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: EthTile,
        base: u64,
    ) -> Result<NiuState> {
        use tt_isa::noc::niu::initiator;
        if d.transport().is_simulated() {
            return Err(LinkError::Invalid(
                "ttsim does not model an Ethernet tile's NIU counters and ends the process on a \
                 read of most (divergence row 106): silicon-only",
            ));
        }
        let c = tile.coord();
        let mut s = NiuState::default();
        for i in 0..16u64 {
            s.counters[i as usize] = d.read32(w, c, base + 0x200 + i * 4)?;
            s.outstanding[i as usize] = d.read32(w, c, base + 0x240 + i * 4)? as u8;
        }
        for k in 0..4u64 {
            s.cmd_ctrl[k as usize] =
                d.read32(w, c, base + k * initiator::STRIDE + initiator::CMD_CTRL)?;
        }
        for (i, off) in [
            initiator::TARG_ADDR_LO,
            initiator::RET_ADDR_LO,
            initiator::CTRL,
            initiator::AT_LEN_BE,
        ]
        .into_iter()
        .enumerate()
        {
            s.initiator0[i] = d.read32(w, c, base + off)?;
        }
        Ok(s)
    }

    /// `tile`'s link health ([`LinkHealth`]): host reads of base firmware's
    /// L1 and of Ethernet registers, never a write. Silicon-only (ttsim models
    /// neither).
    pub fn link_health<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: EthTile,
    ) -> Result<LinkHealth> {
        if d.transport().is_simulated() {
            return Err(LinkError::Invalid(
                "ttsim does not model base firmware's link status: silicon-only",
            ));
        }
        const LIVE: u64 = tt_isa::eth::BOOT_RESULTS + 512;
        let c = tile.coord();
        let mut r = |addr: u64| d.read32(w, c, addr);
        let word = |i: u64| LIVE + 4 * i;
        let mut h = LinkHealth {
            retrain_count: r(word(0))?,
            rx_link_up: r(word(1))?,
            link_flap_count: r(word(2))?,
            link_poll_alive_count: r(word(3))?,
            frames_rxd_dropped: r(word(26))?,
            corr_cw: r(word(36))?,
            uncorr_cw: r(word(38))?,
            txq2_resend: r(word(44))?,
            rxq2_drop: r(word(50))?,
            pcs_status: r(0xFFB9_800C)?,
            txq2: [0; 16],
        };
        for i in 0..16u64 {
            h.txq2[i as usize] = r(tt_isa::eth::txq_base(tt_isa::eth::DATA_QUEUE) + 4 * i)?;
        }
        Ok(h)
    }

    /// `end`'s mailbox words ([`EndState`]), on the chip `d` opens. Reads only.
    pub fn state<T: Transport>(d: &mut Device<T>, w: &Window, end: EthTile) -> Result<EndState> {
        let c = end.coord();
        let mut r = |addr: u64| d.read32(w, c, addr);
        Ok(EndState {
            heartbeat: r(tt_isa::eth::MAILBOX_BASE + tt_isa::mailbox::offset::HEARTBEAT)?,
            error: r(mover::ERROR)?,
            sent: r(mover::SENT)?,
            acked: r(mover::ACKED)?,
            ack_word: r(mover::ACK)?,
            received: r(mover::RECEIVED)?,
            inbox: [r(mover::INBOX)?, r(mover::INBOX + 28)?],
            queue_len: r(mover::queue::LEN)?,
            issued: r(mover::queue::ISSUED)?,
            limit: r(mover::queue::LIMIT)?,
            ready: r(mover::queue::READY)?,
            signalled: r(mover::queue::SIGNALLED)?,
            phase: r(mover::queue::PHASE)?,
            noc_stuck: r(mover::queue::NOC_STUCK)?,
            last_old: r(mover::queue::LAST_OLD)?,
            anomalies: r(mover::queue::ANOMALIES)?,
            anomaly: [
                r(mover::queue::ANOMALY_PREV)?,
                r(mover::queue::ANOMALY_OLD)?,
            ],
        })
    }

    /// Start or stop recording at `end` ([`mover::TRACE`]), emptying its
    /// ring. Only between sends: the mover appends while it works.
    ///
    /// Refused on the simulator, which does not model the cycle counter the
    /// mover stamps events with (divergence row 71).
    pub fn set_trace<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
        on: bool,
    ) -> Result<()> {
        if on && d.transport().is_simulated() {
            return Err(LinkError::Invalid(
                "ttsim does not model E1's cycle counter (divergence row 71): tracing is silicon-only",
            ));
        }
        let c = end.coord();
        d.write32(w, c, mover::TRACE_COUNT, 0)?;
        d.write32(w, c, mover::TRACE, u32::from(on))?;
        // Posted: read back so the next send finds the ring empty.
        let _ = d.read32(w, c, mover::TRACE)?;
        Ok(())
    }

    /// What `end` recorded since [`Mover::set_trace`] or the last take, in
    /// order, and empty its ring. Refuses a ring that filled, rather than
    /// returning the part that fitted as all of it.
    pub fn take_trace<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
    ) -> Result<Vec<EthEvent>> {
        let c = end.coord();
        let n = d.read32(w, c, mover::TRACE_COUNT)?;
        if n >= mover::TRACE_EVENTS {
            return Err(LinkError::Invalid(
                "the E1 trace ring filled; events were dropped",
            ));
        }
        let mut bytes = vec![0u8; n as usize * mover::TRACE_RECORD_BYTES as usize];
        d.eth_read(w, end, mover::TRACE_RING, &mut bytes)?;
        d.write32(w, c, mover::TRACE_COUNT, 0)?;
        let _ = d.read32(w, c, mover::TRACE_COUNT)?;
        Ok(bytes
            .chunks_exact(mover::TRACE_RECORD_BYTES as usize)
            .map(|r| {
                let word = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
                EthEvent {
                    event: word(0),
                    seq: word(4),
                    cycles: word(8),
                }
            })
            .collect())
    }

    fn wait_acked<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        t: EthTile,
        seq: u32,
    ) -> Result<()> {
        let started = Instant::now();
        let simulated = d.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let acked = d.read32(w, t.coord(), mover::ACKED)?;
            if acked == seq {
                return Ok(());
            }
            let code = d.read32(w, t.coord(), mover::ERROR)?;
            if code != 0 {
                return Err(LinkError::Mover { code });
            }
            let expired = if simulated {
                ticks > 20_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(LinkError::TimedOut { seq, acked });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }
}
