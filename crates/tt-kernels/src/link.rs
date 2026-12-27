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

mod stream;
pub use stream::{QueueStream, RingShape, StreamFault, StreamStats};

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
    /// A ring did not write out the pages waited for within the deadline:
    /// both ends' counts, the sender's first ([`Mover::wait_ring`]). A
    /// doorbell short of the page (`ready`) is a credit never given.
    RingStalled {
        want: u32,
        sender: RingState,
        receiver: RingState,
    },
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
            LinkError::Mover { code } => write!(
                f,
                "the E1 mover gave up with code {code} ({})",
                mover::error::name(*code)
            ),
            LinkError::TimedOut { seq, acked } => {
                write!(
                    f,
                    "transfer {seq} was not acknowledged (last acknowledged: {acked})"
                )
            }
            LinkError::NotStarted => write!(f, "E1 did not start"),
            LinkError::RingStalled {
                want,
                sender,
                receiver,
            } => {
                let why = if (sender.ready.wrapping_sub(*want) as i32) < 0 {
                    "its doorbell was not credited that far"
                } else {
                    "the pages did not move"
                };
                write!(
                    f,
                    "the ring did not write out {want} pages: {why} (sender {sender:?}, receiver {receiver:?})"
                )
            }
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

/// One list entry checked and encoded ([`Mover::encode`]): its eight words
/// and, for a vectored entry, its pieces' words. Where the pieces are laid
/// is set when the entry is written ([`Encoded::entry_bytes`]).
#[derive(Clone, Debug)]
pub struct Encoded {
    words: [u32; 8],
    pieces: Vec<[u32; 4]>,
}

impl Encoded {
    /// Its pieces (0 for a single transfer).
    pub fn pieces(&self) -> u32 {
        self.pieces.len() as u32
    }

    /// The entry's 32 bytes, its pieces laid from piece `first`
    /// (counted from [`mover::queue::PIECES_AT`]).
    fn entry_bytes(&self, first: u32) -> [u8; mover::queue::ENTRY_BYTES as usize] {
        let mut words = self.words;
        if !self.pieces.is_empty() {
            words[1] = first;
        }
        let mut out = [0u8; mover::queue::ENTRY_BYTES as usize];
        for (o, v) in out.chunks_exact_mut(4).zip(words) {
            o.copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Its pieces' bytes, in order.
    fn piece_bytes(&self) -> Vec<u8> {
        self.pieces
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }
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
/// retrains, flaps, and a TX command that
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
    /// Each direction's last sequence number: its start ([`Mover::start_seq`])
    /// until the first send.
    seq: [u32; 2],
    /// Each direction's first sequence number less one: what its sender's
    /// `SENT` and `ACKED` and its receiver's `RECEIVED` start at.
    start: [u32; 2],
    /// Whether a host-posted send has been made in each direction.
    posted: [bool; 2],
    /// Whether each direction's end has a queue loaded: no host-posted send
    /// follows a queue in one start (a queue may follow posted sends once
    /// they are acknowledged).
    queued: [bool; 2],
    /// The NoC both ends issue on (`mover::queue::NOC`).
    niu: Niu,
    deadline: Duration,
    /// Ring mode's geometry, the same at both ends ([`Mover::start_ring`]).
    ring: Option<RingGeometry>,
    /// The one direction a queue may send in and its window ([`Mover::start_one_way`]).
    one_way: Option<(Dir, u32)>,
}

/// A ring's slots ([`mover::ring`]): `depth` slots of `slot_bytes` each way.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RingGeometry {
    pub depth: u32,
    pub slot_bytes: u32,
}

impl RingGeometry {
    fn check(self) -> Result<()> {
        let r = mover::ring::SLOTS_BYTES;
        if self.depth == 0
            || self.depth > mover::ring::MAX_DEPTH
            || self.slot_bytes == 0
            || self.slot_bytes % 64 != 0
            || self.slot_bytes > mover::ring::SLOT_MAX
            || u64::from(self.depth) * u64::from(self.slot_bytes) > r
        {
            return Err(LinkError::Invalid(
                "a ring is 1..=8 slots of 64-byte multiples up to 32 KiB, 128 KiB at most",
            ));
        }
        Ok(())
    }
}

/// Where a ring page's bytes come from on the sending chip.
#[derive(Clone, Debug)]
pub enum Fill {
    /// A producer writes the slot itself (a Tensix NC's `WRITE_L1` at the
    /// tile's translated coordinate, `crate::channel::Ring::eth`) and credits
    /// [`mover::ring::READY`]: E1 reads nothing.
    Pushed,
    /// E1 reads each `(source, offset in the slot, len)` into the slot over
    /// NoC #1 once the doorbell lets the page go.
    Pieces(Vec<(Source, u32, u32)>),
}

/// One page of a ring ([`Mover::load_ring`]): `len` bytes from the slot's
/// start go over the wire; on arrival each `(offset, len, dest)` of `out` is
/// written out (none: the page stays in the RX slot), then `signal`.
#[derive(Clone, Debug)]
pub struct RingPage {
    pub fill: Fill,
    pub len: u32,
    pub out: Vec<(u32, u32, Dest)>,
    pub signal: Signal,
}

/// Ring mode's counts at one end ([`Mover::ring_state`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RingState {
    pub error: u32,
    pub ready: u32,
    pub filled: u32,
    pub sent: u32,
    pub acked: u32,
    pub seen: u32,
    pub done: u32,
    pub phase: u32,
    /// The meter: passes the receiver's landing watermark held (the RX
    /// queue's writes outstanding), and passes the sender found its queue
    /// busy with a command to give (`ring::RX_LAND_STALLS`, `TX_QUEUE_BUSY`).
    pub land_stalls: u32,
    pub queue_busy: u32,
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
const MAILBOX_SPAN: usize = (mover::ring::END - tt_isa::eth::MAILBOX_BASE) as usize;

static PROBE_SEQ_START: std::sync::Mutex<Option<[u32; 2]>> = std::sync::Mutex::new(None);

/// Start every later queue-mode [`Mover`] of this process at `starts`
/// (`[a -> b, b -> a]`, each nonzero) instead of at random (`None`): the
/// simulator gates' way to a start near the wrap. Never for real work.
#[doc(hidden)]
pub fn probe_seq_start(starts: Option<[u32; 2]>) {
    if let Some(s) = starts {
        assert!(s.iter().all(|&s| s != 0), "a start is never 0");
    }
    *PROBE_SEQ_START.lock().unwrap_or_else(|e| e.into_inner()) = starts;
}

/// Each direction's start for a new session of a mover: random and nonzero, so
/// a record or acknowledgement an earlier session left on the wire (or a
/// partner of one) is out of sequence for this one, not taken (`mover::INBOX`).
/// The host's clock, the process, a count of this process's starts and a
/// stack address, spread by SplitMix64.
fn session_starts() -> [u32; 2] {
    if let Some(s) = *PROBE_SEQ_START.lock().unwrap_or_else(|e| e.into_inner()) {
        return s;
    }
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let local = 0u8;
    let mut x = clock
        ^ (u64::from(std::process::id()) << 40)
        ^ count.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (std::ptr::addr_of!(local) as u64).rotate_left(17);
    [0, 1].map(|_| loop {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let v = (z ^ (z >> 31)) as u32;
        if v != 0 {
            break v;
        }
    })
}

/// [`session_starts`] for a window, whose numbers do not skip 0: in the lower half, since a session
/// that passed 0 in its first lap would take a place still empty for that record.
fn window_starts() -> [u32; 2] {
    let probe = *PROBE_SEQ_START.lock().unwrap_or_else(|e| e.into_inner());
    probe.unwrap_or_else(|| session_starts().map(|s| (s >> 1).max(1)))
}

/// Start `image` on E1 at `t`: its mailbox zeroed but for its identity and
/// configuration, and, in queue mode, `seqs`: its sends' start (`SENT` and
/// `ACKED`) and its partner's (`RECEIVED`).
#[allow(clippy::too_many_arguments)]
fn start_end<T: Transport>(
    d: &mut Device<T>,
    w: &Window,
    t: EthTile,
    image: &[u8],
    niu: Niu,
    ring: Option<RingGeometry>,
    seqs: [u32; 2],
    window: u32,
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
    put(&mut mb, mover::SENT, seqs[0]);
    put(&mut mb, mover::ACKED, seqs[0]);
    put(&mut mb, mover::RECEIVED, seqs[1]);
    put(&mut mb, mover::queue::WINDOW, window);
    if window != 0 {
        // A window's two counts acknowledged are numbers of transfers too.
        for at in [mover::ring::TX_ACKED, mover::ring::TX_ACKED + 4] {
            put(&mut mb, at, seqs[0]);
        }
    }
    if let Some(g) = ring {
        put(&mut mb, mover::ring::MODE, 1);
        put(&mut mb, mover::ring::DEPTH, g.depth);
        put(&mut mb, mover::ring::SLOT_BYTES, g.slot_bytes);
        put(&mut mb, mover::queue::DOORBELL_X, mover::NO_TILE);
        put(&mut mb, mover::ring::TX_FREED_XY, mover::NO_TILE);
    }
    d.eth_write(w, t, tt_isa::eth::MAILBOX_BASE, &mb)?;
    d.load_and_start_e1(w, t, image)?;
    match d.wait_for_e1_status(w, t, 400_000, |s| s == status::RUNNING)? {
        Ok(_) => Ok(()),
        Err(_) => Err(LinkError::NotStarted),
    }
}

/// [`Mover::start_on`]'s refusal of NoC #0 off the simulator.
fn refuse_noc0(niu: Niu, simulated: bool) -> Result<()> {
    if niu == Niu::Noc0 && !simulated {
        return Err(LinkError::Invalid(
            "E1 on NoC #0 collides with base firmware on E0 (docs/guide/multi-card.md): \
             silicon E1s issue on NoC #1 only",
        ));
    }
    Ok(())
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
        refuse_noc0(
            niu,
            a.transport().is_simulated() && b.transport().is_simulated(),
        )?;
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
        let start = session_starts();
        start_end(a, wa, link.a, image, niu, None, start, 0)?;
        start_end(b, wb, link.b, image, niu, None, [start[1], start[0]], 0)?;
        Ok(Mover {
            link,
            seq: start,
            start,
            posted: [false, false],
            queued: [false, false],
            niu,
            deadline: Duration::from_secs(2),
            ring: None,
            one_way: None,
        })
    }

    /// [`Mover::start_on`] for a link whose queue sends in `dir` only, `window` transfers under
    /// way at once ([`mover::queue::WINDOW`]; 0, one at a time as [`Mover::start_on`]). A
    /// transfer is then a vectored entry of at most [`Mover::max_transfer`] bytes. Host-posted
    /// sends go either way until the queue is loaded, and none after.
    #[allow(clippy::too_many_arguments)]
    pub fn start_one_way<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        niu: Niu,
        dir: Dir,
        window: u32,
    ) -> Result<Self> {
        if !mover::queue::is_window(window) {
            return Err(LinkError::Invalid(
                "a window is 0 or a power of two up to WINDOW_MAX",
            ));
        }
        if window == 0 {
            return Self::start_on(a, wa, b, wb, link, image, niu);
        }
        refuse_noc0(
            niu,
            a.transport().is_simulated() && b.transport().is_simulated(),
        )?;
        let start = window_starts();
        start_end(a, wa, link.a, image, niu, None, start, window)?;
        let back = [start[1], start[0]];
        start_end(b, wb, link.b, image, niu, None, back, window)?;
        Ok(Mover {
            link,
            seq: start,
            start,
            posted: [false, false],
            queued: [false, false],
            niu,
            deadline: Duration::from_secs(2),
            ring: None,
            one_way: Some((dir, window)),
        })
    }

    /// The most bytes a queue's transfer takes, its data and its pieces ([`vectored_bytes`]).
    pub fn max_transfer(&self) -> u32 {
        match self.one_way {
            Some((_, window)) => mover::queue::window_slot_bytes(window),
            None => mover::MAX_LEN,
        }
    }

    pub fn link(&self) -> Link {
        self.link
    }

    /// `dir`'s start: its first send is numbered `mover::next_seq` of it, and
    /// each later one the next (`mover::seq_count` counts them); a window's
    /// `k`th transfer (`queue::ISSUED`) is numbered this plus `k`. Random for
    /// each mover ([`probe_seq_start`] fixes it), never 0; 0 in ring mode.
    pub fn start_seq(&self, dir: Dir) -> u32 {
        self.start[self.end(dir).1]
    }

    /// Name the Tensix tile `tile` on `end`'s chip whose `dataflow::ABORT` word
    /// `end`'s E1 writes `mover::ANOMALY_ABORT` into, once, when a record or
    /// acknowledgement comes out of sequence ([`mover::ABORT_TILE`]): the tile
    /// whose credit waits a stopped mover would otherwise leave waiting (a
    /// mesh's unit 0). `None`: none, an anomaly only stops E1. Read back.
    pub fn set_abort_tile<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
        tile: Option<NocCoord<Noc0>>,
    ) -> Result<()> {
        let word = match tile {
            None => 0,
            Some(c) => {
                if !tt_isa::noc::grid::is_tensix_geometry(c.x(), c.y()) {
                    return Err(LinkError::Invalid(
                        "an anomaly's abort goes to a Tensix tile's coordinate",
                    ));
                }
                mover::signal_word(c.x(), c.y())
            }
        };
        let c = end.coord();
        d.write32(w, c, mover::ABORT_TILE, word)?;
        if d.read32(w, c, mover::ABORT_TILE)? != word {
            return Err(LinkError::Invalid(
                "the E1's abort tile did not read back as written",
            ));
        }
        Ok(())
    }

    /// Start `image` on E1 at both ends of `link` in **ring mode**
    /// ([`mover::ring`]), every NoC request on NoC #1, with `geometry`'s
    /// slots each way and every count at zero. Pages are loaded with
    /// [`Mover::load_ring`]. Queue mode and host-posted sends are off.
    #[allow(clippy::too_many_arguments)]
    pub fn start_ring<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        geometry: RingGeometry,
    ) -> Result<Self> {
        geometry.check()?;
        let zero = [0, 0];
        start_end(a, wa, link.a, image, Niu::Noc1, Some(geometry), zero, 0)?;
        start_end(b, wb, link.b, image, Niu::Noc1, Some(geometry), zero, 0)?;
        Ok(Mover {
            link,
            seq: [0, 0],
            start: [0, 0],
            posted: [false, false],
            queued: [true, true],
            niu: Niu::Noc1,
            deadline: Duration::from_secs(2),
            ring: Some(geometry),
            one_way: None,
        })
    }

    /// The ring's geometry, if this mover runs one.
    pub fn ring_geometry(&self) -> Option<RingGeometry> {
        self.ring
    }

    /// Load `pages` into `dir`'s ring: the sender's TX entries on chip `s`
    /// (`ds`), the receiver's RX entries on the other (`dr`). The ring's next
    /// page is the list's first, and page `k` after it is entry `k % len`,
    /// so a list that holds one replay's pages serves every replay unloaded.
    /// Page `k` goes once `doorbell` reaches `k + 1`. With `freed`, the
    /// sender increments that Tensix credit word on chip `s` by one for each
    /// slot the receiver frees: a pushing producer's `channel::Ring::freed`.
    ///
    /// Only while the ring is idle: every page filled has been sent and
    /// written out, and the doorbell is not ahead of them. Every page and
    /// piece is checked here, so E1 is never handed one it would refuse.
    #[allow(clippy::too_many_arguments)]
    pub fn load_ring<T: Transport, U: Transport>(
        &mut self,
        ds: &mut Device<T>,
        ws: &Window,
        dr: &mut Device<U>,
        wr: &Window,
        dir: Dir,
        doorbell: Doorbell,
        freed: Option<(NocCoord<Noc0>, u32)>,
        pages: &[RingPage],
    ) -> Result<u32> {
        self.load_ring_with(ds, ws, dr, wr, dir, doorbell, freed, pages)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_ring_with<T: Transport, U: Transport>(
        &mut self,
        ds: &mut Device<T>,
        ws: &Window,
        dr: &mut Device<U>,
        wr: &Window,
        dir: Dir,
        doorbell: Doorbell,
        freed: Option<(NocCoord<Noc0>, u32)>,
        pages: &[RingPage],
    ) -> Result<u32> {
        use mover::ring as r;
        let g = self
            .ring
            .ok_or(LinkError::Invalid("this mover runs no ring"))?;
        let (tx, _) = self.end(dir);
        let rx = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        if pages.is_empty() || pages.len() > r::MAX_ENTRIES as usize {
            return Err(LinkError::Invalid(
                "a ring holds 1..=ring::MAX_ENTRIES pages",
            ));
        }
        let word = |v: &mut Vec<u8>, w: u32| v.extend_from_slice(&w.to_le_bytes());
        let (mut tx_entries, mut rx_entries) = (Vec::new(), Vec::new());
        let (mut tx_pieces, mut rx_pieces) = (Vec::new(), Vec::new());
        let (mut ntx, mut nrx) = (0u32, 0u32);
        let requests = |lens: &mut dyn Iterator<Item = u32>| -> u32 {
            lens.map(|l| l.div_ceil(tt_isa::noc::niu::MAX_REQUEST_BYTES))
                .sum()
        };
        for p in pages {
            let pulled = match &p.fill {
                Fill::Pieces(ps) => requests(&mut ps.iter().map(|x| x.2)),
                Fill::Pushed => 0,
            };
            if pulled > r::MAX_PAGE_REQUESTS
                || requests(&mut p.out.iter().map(|x| x.1)) > r::MAX_PAGE_REQUESTS
            {
                return Err(LinkError::Invalid(
                    "a page's pieces take over 128 NoC requests",
                ));
            }
            if p.len == 0 || p.len % 16 != 0 || p.len > g.slot_bytes {
                return Err(LinkError::Invalid(
                    "a page is whole 16-byte units, at most a slot",
                ));
            }
            let in_page = |off: u32, len: u32| {
                len > 0
                    && len % 16 == 0
                    && off % 16 == 0
                    && off.checked_add(len).is_some_and(|e| e <= p.len)
            };
            let first = ntx;
            if let Fill::Pieces(ps) = &p.fill {
                if ps.is_empty() || ps.len() > r::MAX_PAGE_PIECES as usize {
                    return Err(LinkError::Invalid("a pulled page has 1..=64 pieces"));
                }
                for &(src, off, len) in ps {
                    if !in_page(off, len) {
                        return Err(LinkError::Invalid("a piece outside its page"));
                    }
                    if let Source::Dram(range) = src {
                        if range.offset() % 64 != u64::from(off % 64) {
                            return Err(LinkError::Invalid(
                                "a GDDR piece's offset is congruent with its slot offset mod 64",
                            ));
                        }
                    }
                    if matches!(src, Source::Staged) {
                        return Err(LinkError::Invalid(
                            "a ring piece reads a Tensix tile or GDDR",
                        ));
                    }
                    let (sx, sy, sa) = source_words(src, len, self.niu)?;
                    check_lengths(len, sa, 0)?;
                    for v in [mover::queue::xy(sx as u8, sy as u8), sa, off, len] {
                        word(&mut tx_pieces, v);
                    }
                    ntx += 1;
                }
            }
            let n = ntx - first;
            for v in [first, n, p.len, 0, 0, 0, 0, 0] {
                word(&mut tx_entries, v);
            }
            let first = nrx;
            if p.out.len() > r::MAX_PAGE_PIECES as usize {
                return Err(LinkError::Invalid(
                    "a page is written out in at most 64 pieces",
                ));
            }
            for &(off, len, dst) in &p.out {
                if !in_page(off, len) || matches!(dst, Dest::Landed) {
                    return Err(LinkError::Invalid(
                        "a write-out outside its page, or to no place",
                    ));
                }
                let (dx, dy, da) = dest_words(dst, len, self.niu)?;
                check_lengths(len, 0, da)?;
                for v in [off, len, mover::queue::xy(dx as u8, dy as u8), da] {
                    word(&mut rx_pieces, v);
                }
                nrx += 1;
            }
            let (sig, sig_addr) = signal_words(p.signal, self.niu)?;
            if matches!(p.signal, Signal::PartnerReady | Signal::Ethernet(_)) {
                return Err(LinkError::Invalid(
                    "a ring page signals a Tensix credit word or nothing",
                ));
            }
            for v in [first, nrx - first, p.len, sig, sig_addr, 0, 0, 0] {
                word(&mut rx_entries, v);
            }
        }
        // Each side's tables in the descriptors' region: the TX side from its
        // start, the RX side down from its end, refused where they would meet
        // the other direction's on the same E1.
        let region = r::DESCRIPTORS;
        let tx_entry_at = region.start;
        let tx_piece_at = tx_entry_at + tx_entries.len() as u64;
        let tx_end = tx_piece_at + tx_pieces.len() as u64;
        let rx_piece_at = region.end - rx_pieces.len() as u64;
        let rx_entry_at = rx_piece_at - rx_entries.len() as u64;
        if tx_end > region.end || rx_entry_at < region.start {
            return Err(LinkError::Invalid(
                "the pages' descriptors exceed ring::DESCRIPTORS",
            ));
        }
        let (fx, faddr) = match freed {
            None => (mover::NO_TILE, 0),
            Some((c, addr)) => {
                check_credit_word(c, addr)?;
                (mover::queue::xy(c.x(), c.y()), addr)
            }
        };
        let (bx, by, baddr) = match doorbell {
            Doorbell::Ready => (mover::NO_TILE, 0, 0),
            Doorbell::Tensix(c, addr) => {
                check_credit_word(c, addr)?;
                (c.x() as u32, c.y() as u32, addr)
            }
        };
        // Idle: everything filled is sent and written out.
        let (ct, cr) = (tx.coord(), rx.coord());
        let sent = ds.read32(ws, ct, r::TX_SENT)?;
        let filled = ds.read32(ws, ct, r::TX_FILLED)?;
        let done = dr.read32(wr, cr, r::RX_DONE)?;
        let acked = ds.read32(ws, ct, r::TX_ACKED)?;
        if filled != sent || done != sent || acked != sent {
            return Err(LinkError::Invalid(
                "the ring is not idle: reload only when it is",
            ));
        }
        if ds.read32(ws, ct, r::TX_LEN)? != 0 {
            // The ring's own doorbell is `ring::READY`, not the queue's.
            let old = if ds.read32(ws, ct, mover::queue::DOORBELL_X)? == mover::NO_TILE {
                ds.read32(ws, ct, r::READY)?
            } else {
                self.doorbell_value(ds, ws, ct)?
            };
            if (old.wrapping_sub(sent) as i32) > 0 {
                return Err(LinkError::Invalid(
                    "the ring's doorbell is ahead of what it sent",
                ));
            }
        }
        // The other direction's tables on the same E1s, if loaded.
        if dr.read32(wr, cr, r::TX_LEN)? != 0 {
            let end = u64::from(dr.read32(wr, cr, r::TX_PIECE_AT)?)
                + u64::from(dr.read32(wr, cr, r::TX_PIECE_N)?) * r::PIECE_BYTES;
            if end > rx_entry_at {
                return Err(LinkError::Invalid(
                    "the receiver's descriptors would meet its own ring's",
                ));
            }
        }
        if ds.read32(ws, ct, r::RX_LEN)? != 0
            && u64::from(ds.read32(ws, ct, r::RX_ENTRY_AT)?) < tx_end
        {
            return Err(LinkError::Invalid(
                "the sender's descriptors would meet its partner ring's",
            ));
        }
        // The receiver first, so no record finds it without its entries.
        dr.write32(wr, cr, r::RX_LEN, 0)?;
        let _ = dr.read32(wr, cr, r::RX_LEN)?;
        dr.eth_write_fenced(wr, rx, rx_entry_at, &rx_entries)?;
        if !rx_pieces.is_empty() {
            dr.eth_write_fenced(wr, rx, rx_piece_at, &rx_pieces)?;
        }
        for (addr, v) in [
            (r::RX_ENTRY_AT, rx_entry_at as u32),
            (r::RX_PIECE_AT, rx_piece_at as u32),
            (r::RX_PIECE_N, nrx),
        ] {
            dr.write32(wr, cr, addr, v)?;
        }
        dr.write32(wr, cr, r::RX_BASE, sent)?;
        let _ = dr.read32(wr, cr, r::RX_BASE)?;
        dr.write32(wr, cr, r::RX_LEN, pages.len() as u32)?;
        let _ = dr.read32(wr, cr, r::RX_LEN)?;
        ds.write32(ws, ct, r::TX_LEN, 0)?;
        let _ = ds.read32(ws, ct, r::TX_LEN)?;
        ds.eth_write_fenced(ws, tx, tx_entry_at, &tx_entries)?;
        if !tx_pieces.is_empty() {
            ds.eth_write_fenced(ws, tx, tx_piece_at, &tx_pieces)?;
        }
        for (addr, v) in [
            (r::TX_ENTRY_AT, tx_entry_at as u32),
            (r::TX_PIECE_AT, tx_piece_at as u32),
            (r::TX_PIECE_N, ntx),
            (mover::queue::DOORBELL_X, bx),
            (mover::queue::DOORBELL_Y, by),
            (mover::queue::DOORBELL_ADDR, baddr),
            (r::TX_FREED_XY, fx),
            (r::TX_FREED_ADDR, faddr),
            (r::TX_BASE, sent),
        ] {
            ds.write32(ws, ct, addr, v)?;
        }
        let _ = ds.read32(ws, ct, r::TX_BASE)?;
        ds.write32(ws, ct, r::TX_LEN, pages.len() as u32)?;
        let _ = ds.read32(ws, ct, r::TX_LEN)?;
        Ok(sent)
    }

    /// Set the sending end's ring doorbell ([`mover::ring::READY`]) to `count`
    /// ([`Doorbell::Ready`]): pages before `count` may go.
    pub fn ring_ready<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        count: u32,
    ) -> Result<()> {
        let c = self.end(dir).0.coord();
        d.write32(w, c, mover::ring::READY, count)?;
        Ok(())
    }

    /// Wait until `dir`'s receiver has written out `pages` pages (its
    /// `RX_DONE`, modulo 2^32) and the sender has their acknowledgement (the
    /// ring settled: its slots free, a reload allowed), reporting a mover
    /// error at either end, and [`LinkError::RingStalled`] with both ends'
    /// counts past the deadline.
    #[allow(clippy::too_many_arguments)]
    pub fn wait_ring<T: Transport, U: Transport>(
        &self,
        ds: &mut Device<T>,
        ws: &Window,
        dr: &mut Device<U>,
        wr: &Window,
        dir: Dir,
        pages: u32,
    ) -> Result<()> {
        let (tx, _) = self.end(dir);
        let rx = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        let started = Instant::now();
        let simulated = ds.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let r = Self::ring_state(dr, wr, rx)?;
            let s = Self::ring_state(ds, ws, tx)?;
            let at = |v: u32| (v.wrapping_sub(pages) as i32) >= 0;
            if at(r.done) && at(s.acked) {
                return Ok(());
            }
            for code in [s.error, r.error] {
                if code != 0 {
                    return Err(LinkError::Mover { code });
                }
            }
            let expired = if simulated {
                ticks > 2_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(LinkError::RingStalled {
                    want: pages,
                    sender: s,
                    receiver: r,
                });
            }
            ds.tick(CYCLES_PER_POLL / 2);
            dr.tick(CYCLES_PER_POLL / 2);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// `end`'s ring counts ([`RingState`]). Reads only.
    pub fn ring_state<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
    ) -> Result<RingState> {
        use mover::ring as r;
        let c = end.coord();
        let mut q = |addr: u64| d.read32(w, c, addr);
        Ok(RingState {
            error: q(mover::ERROR)?,
            ready: q(r::READY)?,
            filled: q(r::TX_FILLED)?,
            sent: q(r::TX_SENT)?,
            acked: q(r::TX_ACKED)?,
            seen: q(r::RX_SEEN)?,
            done: q(r::RX_DONE)?,
            phase: q(mover::queue::PHASE)?,
            land_stalls: q(r::RX_LAND_STALLS)?,
            queue_busy: q(r::TX_QUEUE_BUSY)?,
        })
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
        // A window's slots are both ends' every buffer: once it runs, none is left for a post.
        let window_runs = self.one_way.is_some() && self.queued != [false, false];
        if self.queued[i] || window_runs {
            return Err(LinkError::Invalid(
                "this end runs a queue: host-posted sends do not mix with it",
            ));
        }
        let (sx, sy, sa) = source_words(src, len, self.niu)?;
        let (dx, dy, da) = dest_words(dst, len, self.niu)?;
        check_lengths(len, sa, da)?;
        let c = tile.coord();
        // One send at a time: a descriptor written over one not yet sent, or
        // a second send before the first's acknowledgement, is refused here
        // (its acknowledgement would be out of sequence on the card).
        if self.posted[i] && d.read32(w, c, mover::ACKED)? != self.seq[i] {
            return Err(LinkError::Invalid(
                "a host-posted send waits for the last one's acknowledgement (Mover::wait)",
            ));
        }
        self.posted[i] = true;
        self.seq[i] = mover::next_seq(self.seq[i]);
        let seq = self.seq[i];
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
    /// After host-posted sends in that direction only once every one is
    /// acknowledged (its numbers go on from theirs). A list may be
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
    /// `mover::queue::PIECES_AT`, right after the entries (`mover::queue::fits`).
    /// A list the region does not hold is streamed instead ([`Mover::stream_start`]).
    pub fn load_entries<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        list: &[Entry],
        limit: u32,
    ) -> Result<u32> {
        self.queue_may_follow_posts(d, w, dir)?;
        if list.is_empty() || list.len() > mover::queue::MAX as usize {
            return Err(LinkError::Invalid("a queue holds 1..=queue::MAX transfers"));
        }
        let encoded = self.encode(list)?;
        let mut bytes = Vec::with_capacity(list.len() * mover::queue::ENTRY_BYTES as usize);
        let mut pieces: Vec<u8> = Vec::new();
        let mut n_pieces = 0u32;
        for e in &encoded {
            bytes.extend_from_slice(&e.entry_bytes(n_pieces));
            pieces.extend_from_slice(&e.piece_bytes());
            n_pieces += e.pieces();
        }
        if !mover::queue::fits(list.len() as u32, n_pieces) {
            return Err(LinkError::Invalid(
                "a queue's entries and pieces exceed its descriptors (queue::fits)",
            ));
        }
        self.configure(
            d,
            w,
            dir,
            doorbell,
            list.len() as u32,
            (&bytes, &pieces),
            |_| limit,
        )
    }

    /// A queue (loaded or streamed) may start in `dir`: its sends number on from the end's `SENT`
    /// and wait for `ACKED == SENT`, so host-posted sends before it are harmless once every one
    /// is acknowledged (a mesh's bring-up proof, `crate::mesh`); after it none is taken
    /// ([`Mover::post`]), so only the first queue asks.
    pub(crate) fn queue_may_follow_posts<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
    ) -> Result<()> {
        if self.one_way.is_some_and(|(way, _)| way != dir) {
            return Err(LinkError::Invalid(
                "this link's queue sends the other way (Mover::start_one_way)",
            ));
        }
        let (tile, i) = self.end(dir);
        if self.posted[i] && !self.queued[i] {
            let acked = d.read32(w, tile.coord(), mover::ACKED)?;
            if acked != self.seq[i] {
                return Err(LinkError::Invalid(
                    "a queue follows host-posted sends in its direction only once every one \
                     is acknowledged",
                ));
            }
        }
        Ok(())
    }

    /// Check and encode each entry of a list, as the mover would read it
    /// ([`Mover::load_entries`] and [`Mover::stream_start`] alike): every
    /// coordinate, length and alignment the mover checks, and no piece naming
    /// the staging or landing buffer, so the mover is never handed an entry it
    /// would refuse.
    pub fn encode(&self, list: &[Entry]) -> Result<Vec<Encoded>> {
        list.iter().map(|e| self.encode_one(e)).collect()
    }

    fn encode_one(&self, e: &Entry) -> Result<Encoded> {
        Ok(match e {
            Entry::One(_) if self.one_way.is_some() => {
                return Err(LinkError::Invalid(
                    "a window's transfers are vectored entries (Entry::Pieces)",
                ));
            }
            Entry::One(t) => {
                let (sx, sy, sa) = source_words(t.src, t.len, self.niu)?;
                let (dx, dy, da) = dest_words(t.dst, t.len, self.niu)?;
                check_lengths(t.len, sa, da)?;
                let (sig, sig_addr) = signal_words(t.signal, self.niu)?;
                Encoded {
                    words: [
                        mover::queue::xy(sx as u8, sy as u8),
                        sa,
                        mover::queue::xy(dx as u8, dy as u8),
                        da,
                        t.len,
                        sig,
                        sig_addr,
                        0,
                    ],
                    pieces: Vec::new(),
                }
            }
            Entry::Pieces { pieces: ps, signal } => {
                if ps.is_empty() {
                    return Err(LinkError::Invalid("a vectored entry with no pieces"));
                }
                if vectored_bytes(ps) > u64::from(self.max_transfer()) {
                    return Err(LinkError::Invalid(
                        "a vectored entry's data and pieces exceed one transfer",
                    ));
                }
                let (offs, data) = stage_offsets(ps);
                let mut pieces = Vec::with_capacity(ps.len());
                for (p, off) in ps.iter().zip(offs) {
                    if matches!(p.src, Source::Staged) || matches!(p.dst, Dest::Landed) {
                        return Err(LinkError::Invalid(
                            "a piece names the staging or landing buffer",
                        ));
                    }
                    let (sx, sy, sa) = source_words(p.src, p.len, self.niu)?;
                    let (dx, dy, da) = dest_words(p.dst, p.len, self.niu)?;
                    check_lengths(p.len, sa, da)?;
                    pieces.push(mover::queue::piece_words(
                        mover::queue::xy(sx as u8, sy as u8),
                        sa,
                        mover::queue::xy(dx as u8, dy as u8),
                        da,
                        off,
                        p.len,
                    ));
                }
                let (sig, sig_addr) = signal_words(*signal, self.niu)?;
                let v = mover::queue::xy(mover::queue::VECTORED as u8, 0);
                // `words[1]`, the first piece, is set where the pieces are laid.
                Encoded {
                    words: [v, 0, v, ps.len() as u32, data, sig, sig_addr, 0],
                    pieces,
                }
            }
        })
    }

    /// Turn the end of `dir`'s queue on with `slots` entries: the end idle
    /// (a reload's rule), `entries` (from [`mover::queue::LIST`]) and
    /// `pieces` (from [`mover::queue::pieces_at`]`(slots)`) written and
    /// fenced, the doorbell, `limit(issued)`, `READY` and `BASE` written and
    /// fenced, then `LEN`. Returns `ISSUED`, the count the list starts after.
    #[allow(clippy::too_many_arguments)]
    fn configure<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        slots: u32,
        (entries, pieces): (&[u8], &[u8]),
        limit: impl FnOnce(u32) -> u32,
    ) -> Result<u32> {
        let (tile, i) = self.end(dir);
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
        let pieces_at = mover::queue::pieces_at(slots);
        if mover::queue::LIST + entries.len() as u64 == pieces_at {
            // One write when the pieces follow the entries (a loaded list).
            let bytes = [entries, pieces].concat();
            d.eth_write_fenced(w, tile, mover::queue::LIST, &bytes)?;
        } else {
            d.eth_write_fenced(w, tile, mover::queue::LIST, entries)?;
            if !pieces.is_empty() {
                d.eth_write_fenced(w, tile, pieces_at, pieces)?;
            }
        }
        for (addr, v) in [
            (mover::queue::PIECES_AT, pieces_at as u32),
            (mover::queue::DOORBELL_X, bx),
            (mover::queue::DOORBELL_Y, by),
            (mover::queue::DOORBELL_ADDR, baddr),
            (mover::queue::LIMIT, limit(issued)),
            (mover::queue::READY, ready),
            (mover::queue::BASE, issued),
        ] {
            d.write32(w, c, addr, v)?;
        }
        // Posted: every word above must have landed before E1 sees `LEN`.
        let _ = d.read32(w, c, mover::queue::BASE)?;
        d.write32(w, c, mover::queue::LEN, slots)?;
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

    /// Whether the receiving end of `dir` waits for its RX queue's writes
    /// to drain before trusting a record's data (`mover::LANDING_WAIT`, on by
    /// default on silicon). Off is a **probe** only (the Z1 meter's A/B,
    /// review H6): it trusts the TX queue's order alone, as tt-metal does.
    #[doc(hidden)]
    pub fn set_landing_wait<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        on: bool,
    ) -> Result<()> {
        let rx = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        d.write32(w, rx.coord(), mover::LANDING_WAIT, u32::from(on))?;
        let _ = d.read32(w, rx.coord(), mover::LANDING_WAIT)?;
        Ok(())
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
        match self.take_trace_prefix(d, w, end)? {
            (_, true) => Err(LinkError::Invalid(
                "the E1 trace ring filled; events were dropped",
            )),
            (events, false) => Ok(events),
        }
    }

    /// [`Mover::take_trace`], a ring that filled returned as what it holds -- the first
    /// [`mover::TRACE_EVENTS`] events, the mover having stopped there rather than wrapped --
    /// and `true`.
    pub fn take_trace_prefix<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
    ) -> Result<(Vec<EthEvent>, bool)> {
        let c = end.coord();
        let count = d.read32(w, c, mover::TRACE_COUNT)?;
        let filled = count >= mover::TRACE_EVENTS;
        let n = count.min(mover::TRACE_EVENTS);
        let mut bytes = vec![0u8; n as usize * mover::TRACE_RECORD_BYTES as usize];
        d.eth_read(w, end, mover::TRACE_RING, &mut bytes)?;
        d.write32(w, c, mover::TRACE_COUNT, 0)?;
        let _ = d.read32(w, c, mover::TRACE_COUNT)?;
        let events = bytes
            .chunks_exact(mover::TRACE_RECORD_BYTES as usize)
            .map(|r| {
                let word = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
                EthEvent {
                    event: word(0),
                    seq: word(4),
                    cycles: word(8),
                }
            })
            .collect();
        Ok((events, filled))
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
