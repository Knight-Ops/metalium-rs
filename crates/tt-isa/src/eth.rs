//! Ethernet tiles: register map, firmware-owned L1, and the link facts the chip
//! publishes about itself.
//!
//! Sources, in order of authority:
//! * `BlackholeA0/EthernetTile/{README,EthernetTxRx}.md` and
//!   `BabyRISCV/README.md` for the register map.
//! * `BlackholeA0/EthernetTile/Samples/ethdump/ethdump.c` for reset, the reset-PC
//!   override and the boot-results words, which no page documents. Every such
//!   fact is marked `ETHDUMP` and was re-read on both p150a cards and on ttsim
//!   (`crates/tt-tests/tests/{probe_eth,silicon_eth_survey}.rs`).
//! * Measurement, marked `MEASURED`, where neither says anything.
//!
//! # Which core
//!
//! RISCV E0 belongs to Tenstorrent's base firmware: it trains and retrains the
//! link (`BabyRISCV/README.md`). Everything here that starts code does so on E1,
//! as ethdump does, and [`EthCore`] has no way to name E0 as a target for code.

/// L1 per Ethernet tile (`EthernetTile/README.md`).
pub const L1_SIZE: u64 = 512 * 1024;

/// The two RISC-V cores of an Ethernet tile.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EthCore {
    /// Runs Tenstorrent base firmware. Never reset, never loaded.
    E0,
    /// Ours. Free for customer code (`ethdump/README.md`, "Implementation notes").
    E1,
}

impl EthCore {
    /// Its bit in [`SOFT_RESET_0`] (`ethdump.c:450-451`, `ETHDUMP`).
    pub const fn soft_reset_bit(self) -> u32 {
        match self {
            EthCore::E0 => 0x0800,
            EthCore::E1 => 0x1000,
        }
    }
}

/// `RISCV_DEBUG_REG_SOFT_RESET_0` in an Ethernet tile (`ethdump.c:364`, `ETHDUMP`).
///
/// Reads `0x47000` on live tiles of both p150a cards: E1 held, E0 running, and
/// three bits (13, 14, 18) with no documented meaning here. Changes are therefore
/// read-modify-writes of one core's bit, never whole-word writes -- ethdump writes
/// `0` to release E1, which would also clear those three.
pub const SOFT_RESET_0: u64 = 0xFFB1_21B0;
/// Where E1 starts on leaving reset (`ethdump.c:365`, `ETHDUMP`).
pub const E1_RESET_PC: u64 = 0xFFB1_4008;
/// Written by ethdump alongside [`E1_RESET_PC`] with the code's end
/// (`ethdump.c:366,1052`); its effect is undocumented.
pub const E1_END_PC: u64 = 0xFFB1_400C;
/// E1's local data RAM, 8 KiB, not NoC-visible (`BabyRISCV/README.md`).
pub const LOCAL_RAM: u64 = 0xFFB0_0000;
/// Size of each core's local data RAM.
pub const LOCAL_RAM_SIZE: u64 = 8 * 1024;

/// Base-firmware parameter block in L1 (`ethdump.c:362`, `ETHDUMP`).
pub const BOOT_PARAMS: u64 = 0x7_C000;
/// Base-firmware results block in L1 (`ethdump.c:363`, `ETHDUMP`), 256 words.
pub const BOOT_RESULTS: u64 = 0x7_CC00;

/// Word indices into [`BOOT_RESULTS`].
pub mod boot {
    /// Port status; see [`super::PortStatus`] (`ethdump.c:476-477`).
    pub const PORT_STATUS: u64 = 1;
    /// Training status; 2 is "Complete" (`ethdump.c:483-484`).
    pub const TRAIN_STATUS: u64 = 2;
    /// This tile's chip-info block, seven words. `MEASURED`: word 2 of it equals the
    /// chip's ARC telemetry tag 2, words 3..=4 are its MAC (`ethdump.c:515-516`).
    pub const OWN_INFO: u64 = 240;
    /// 2 once the peer's chip info has arrived at [`PEER_INFO`]; `ethdump.c:512`
    /// tests for 1, which on these cards is every tile *without* a live link.
    /// `MEASURED`.
    pub const INFO_EXCHANGE: u64 = 247;
    /// The peer's chip-info block, laid out as [`OWN_INFO`]. `MEASURED`: on both
    /// cards each live tile's `PEER_INFO` equals its cable partner's `OWN_INFO`.
    pub const PEER_INFO: u64 = 248;
    /// Words in a chip-info block.
    pub const INFO_WORDS: u64 = 7;
    /// Offset of the 48-bit MAC within a block: `(hi 24 bits, lo 24 bits)`.
    pub const INFO_MAC: u64 = 3;
    /// [`INFO_EXCHANGE`]'s value once the exchange completed.
    pub const EXCHANGED: u32 = 2;
}

/// `boot::PORT_STATUS` (`ethdump.c:477`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PortStatus {
    Unknown,
    Up,
    Down,
    NoPort,
    Other(u32),
}

impl PortStatus {
    pub const fn from_word(w: u32) -> Self {
        match w {
            0 => PortStatus::Unknown,
            1 => PortStatus::Up,
            2 => PortStatus::Down,
            3 => PortStatus::NoPort,
            o => PortStatus::Other(o),
        }
    }
}

/// A 48-bit MAC address, as the chip-info block carries it.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Mac(pub u64);

impl Mac {
    /// From the block's two words, each holding 24 bits (`ethdump.c:524-526`).
    pub const fn from_words(hi: u32, lo: u32) -> Self {
        Mac(((hi as u64 & 0xFF_FFFF) << 24) | (lo as u64 & 0xFF_FFFF))
    }
}

/// Ethernet L1 that belongs to base firmware on silicon. `MEASURED` by
/// `silicon_eth_survey::ethernet_l1_occupancy`, both cards, both live tiles, two
/// samples three seconds apart: these ranges held data (or changed); all else was
/// zero. Rounded out to 4 KiB pages, and the tail is taken whole from the first
/// occupied page, since it holds [`BOOT_PARAMS`] and [`BOOT_RESULTS`].
pub const FIRMWARE_L1: [core::ops::Range<u64>; 2] = [0x6000..0x7000, 0x7_2000..L1_SIZE];

/// Is `[addr, addr + len)` clear of every firmware-owned range?
pub const fn is_customer_l1(addr: u64, len: u64) -> bool {
    let end = match addr.checked_add(len) {
        Some(e) => e,
        None => return false,
    };
    if end > L1_SIZE {
        return false;
    }
    let mut i = 0;
    while i < FIRMWARE_L1.len() {
        let r = &FIRMWARE_L1[i];
        if addr < r.end && r.start < end {
            return false;
        }
        i += 1;
    }
    true
}

/// Where our E1 image lives and runs from.
pub const E1_IMAGE: u64 = 0x1_0000;
/// Largest E1 image: up to the mailbox.
pub const E1_IMAGE_MAX: u64 = MAILBOX_BASE - E1_IMAGE;
/// The E1 image's mailbox, laid out as [`crate::mailbox::offset`].
pub const MAILBOX_BASE: u64 = 0x1_F000;
/// Our transfer buffers, `0x20000..0x70000`: 320 KiB.
pub const BUFFERS: core::ops::Range<u64> = 0x2_0000..0x7_0000;

/// TX queue `i`'s register block (`EthernetTxRx.md`, "TX Queue Memory Map").
pub const fn txq_base(i: u8) -> u64 {
    0xFFB9_0000 + i as u64 * 0x1000
}
/// RX queue `i`'s register block (`EthernetTxRx.md`, "RX Queue Memory Map").
pub const fn rxq_base(i: u8) -> u64 {
    0xFFB9_4000 + i as u64 * 0x1000
}

/// TX queue register offsets (`EthernetTxRx.md`).
pub mod txq {
    pub const CTRL: u64 = 0x00;
    pub const CMD: u64 = 0x04;
    pub const STATUS: u64 = 0x08;
    pub const MAX_PKT_SIZE_BYTES: u64 = 0x0C;
    pub const TRANSFER_START_ADDR: u64 = 0x14;
    pub const TRANSFER_SIZE_BYTES: u64 = 0x18;
    pub const DEST_ADDR: u64 = 0x1C;
    pub const TRANSFER_CNT: u64 = 0x30;
    pub const TXPKT_CFG_SEL_SW: u64 = 0x80;
    /// `ETH_TXQ_CTRL_KEEPALIVE`: the queue is in TT-link mode.
    pub const CTRL_KEEPALIVE: u32 = 1 << 0;
    /// `ETH_TXQ_STATUS_CMD_ONGOING_BIT`.
    pub const STATUS_CMD_ONGOING: u32 = 1 << 16;
}

/// RX queue register offsets (`EthernetTxRx.md`).
pub mod rxq {
    pub const CTRL: u64 = 0x00;
    /// `ETH_RXQ_OUTSTANDING_WR_CNT`: writes received from the network and not
    /// yet committed to L1. Read-only; not decoded by ttsim (divergence row 62).
    pub const OUTSTANDING_WR_CNT: u64 = 0x50;
    /// `ETH_RXQ_CTRL_PACKET_MODE`: the queue expects TT-link packets.
    pub const CTRL_PACKET_MODE: u32 = 1 << 1;
}

/// A TX queue command (`ETH_TXQ_CMD`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TxCommand {
    Raw,
    L1Write,
    MmioWrite,
}

impl TxCommand {
    /// The word to write, or `None` where the queue cannot send it: queue 2 has
    /// no MMIO-write packets (`EthernetTxRx.md`, TX Queues warning).
    pub const fn word(self, queue: u8) -> Option<u32> {
        match (self, queue) {
            (_, 3..) => None,
            (TxCommand::MmioWrite, 2) => None,
            (TxCommand::Raw, _) => Some(1),
            (TxCommand::L1Write, _) => Some(2),
            (TxCommand::MmioWrite, _) => Some(4),
        }
    }
}

/// The queue this workspace sends on.
///
/// On silicon base firmware puts all three queues in TT-link mode; queue 2 is
/// the one that carries no MMIO or Overlay traffic, so it is the least likely to
/// be shared, and its `TRANSFER_CNT` read 0 before our first send (`MEASURED`).
/// On ttsim only queues 0 and 1 are in TT-link mode, yet an L1 write on queue 2
/// is delivered all the same (divergence row 56).
pub const DATA_QUEUE: u8 = 2;

/// TT-link L1 writes require 16-byte-aligned addresses and a multiple-of-16
/// length (`EthernetTxRx.md`, `ETH_TXQ_TRANSFER_START_ADDR`/`SIZE_BYTES`/`DEST_ADDR`).
pub const TT_LINK_ALIGN: u64 = 16;

/// A tile's position in the Ethernet row, by endpoint index `E0..E13`.
///
/// `MEASURED` on both cards (`silicon_eth_survey::ethernet_niu_identity`) and
/// consistent with `ethdump/README.md`'s table: the index read from each tile's
/// `NOC_ENDPOINT_ID` at raw `(x, 1)`.
pub const ENDPOINT_X: [u8; 14] = [1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10];

/// The Ethernet row of one chip, from the chip's own answer.
///
/// Built from ARC telemetry tag 35, whose bit `i` is set when endpoint `Ei` is
/// enabled (`MEASURED`: `0x3edf` on both cards, and the two clear bits, 5 and 8,
/// are exactly the tiles whose `NIU_CFG_0` carries the harvested bit). Like
/// [`crate::noc::grid::Tensix`], there is no constructor that does not start from
/// a chip.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Ethernet {
    enabled: u16,
}

impl Ethernet {
    /// ttsim's chips: every endpoint present (`probe_eth::survey_ethernet_tiles`:
    /// no tile of either `bh_x2` chip reports harvested).
    pub const FULL: Ethernet = Ethernet { enabled: 0x3FFF };

    /// From ARC telemetry tag 35. Refuses bits beyond `E13`.
    pub const fn from_enabled_mask(mask: u32) -> Option<Self> {
        if mask & !0x3FFF != 0 {
            return None;
        }
        Some(Ethernet {
            enabled: mask as u16,
        })
    }

    /// Raw NoC #0 X of every enabled tile, by endpoint index.
    pub fn tiles(&self) -> impl Iterator<Item = u8> + '_ {
        (0..14)
            .filter(|i| self.enabled & (1 << i) != 0)
            .map(|i| ENDPOINT_X[i])
    }

    /// Is there an enabled Ethernet tile at raw `(x, 1)` on this chip?
    pub fn contains(&self, x: u8) -> bool {
        self.tiles().any(|t| t == x)
    }

    /// The tile at raw `(x, 1)`, if this chip has one there. The only way to
    /// obtain an [`EthTile`], so a harvested tile cannot be named.
    pub fn tile(&self, x: u8) -> Option<EthTile> {
        self.contains(x).then_some(EthTile { x })
    }
}

/// An enabled Ethernet tile of one chip. See [`Ethernet::tile`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct EthTile {
    x: u8,
}

impl EthTile {
    /// Raw NoC #0 X.
    pub const fn x(self) -> u8 {
        self.x
    }

    /// Its NoC #0 coordinate. Row 1 is not X-translated (`NoC/Coordinates.md:28-29`),
    /// so the raw coordinate is also the one a translated NoC accepts; the survey
    /// read every tile this way on both cards.
    pub fn coord(self) -> crate::noc::NocCoord<crate::noc::Noc0> {
        crate::noc::NocCoord::new(self.x, crate::noc::grid::ETHERNET_ROW)
            .expect("row 1 and X <= 16 are in range")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e0_is_never_the_default() {
        assert_eq!(EthCore::E1.soft_reset_bit(), 0x1000);
        assert_ne!(EthCore::E0.soft_reset_bit(), EthCore::E1.soft_reset_bit());
    }

    #[test]
    fn firmware_l1_is_refused() {
        assert!(is_customer_l1(BUFFERS.start, BUFFERS.end - BUFFERS.start));
        assert!(is_customer_l1(E1_IMAGE, E1_IMAGE_MAX + 0x1000));
        assert!(!is_customer_l1(BOOT_RESULTS, 4));
        assert!(!is_customer_l1(0x6FFC, 8));
        assert!(!is_customer_l1(0x7_1FF0, 0x20));
        assert!(!is_customer_l1(L1_SIZE - 4, 8));
        assert!(!is_customer_l1(u64::MAX, 2));
    }

    #[test]
    fn queue_2_has_no_mmio_writes() {
        assert_eq!(TxCommand::L1Write.word(2), Some(2));
        assert_eq!(TxCommand::MmioWrite.word(2), None);
        assert_eq!(TxCommand::MmioWrite.word(0), Some(4));
        assert_eq!(TxCommand::Raw.word(3), None);
    }

    #[test]
    fn endpoint_x_is_a_permutation_of_the_row() {
        let mut xs = ENDPOINT_X;
        xs.sort_unstable();
        assert_eq!(xs, [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16]);
    }

    #[test]
    fn the_measured_mask_drops_the_harvested_tiles() {
        let g = Ethernet::from_enabled_mask(0x3edf).unwrap();
        assert!(!g.contains(5) && !g.contains(14));
        assert_eq!(g.tiles().count(), 12);
        assert!(Ethernet::from_enabled_mask(0x4000).is_none());
    }

    #[test]
    fn mac_packs_like_ethdump() {
        assert_eq!(Mac::from_words(0x208c47, 0x2e120).0, 0x208c_4702_e120);
    }
}

/// The E1 data mover's contract, shared by `tt-firmware`'s `eth_e1` and the
/// host (`tt_kernels::link`), so the layout cannot drift between them.
///
/// One transfer per link direction at a time. Both ends run the same image,
/// and each is a sender and a receiver:
///
/// 1. The host writes a send descriptor into the sending E1's mailbox, `SEQ`
///    last.
/// 2. The sender pulls the data from a Tensix tile into [`TX_STAGE`] (or takes
///    it as the host staged it), TT-link-writes it to the partner's
///    [`RX_LAND`], and then TT-link-writes an [`INBOX`] record: sequence number,
///    length and destination.
/// 3. The receiver sees a new record, waits until its RX queue has no writes
///    outstanding, NoC-writes [`RX_LAND`] into the destination Tensix tile (or
///    leaves it), and TT-link-writes an [`ACK`] back into the sender's mailbox.
///
/// The wait is what makes step 3 safe. TT-link delivers one queue's packets in
/// order -- the receiver discards anything out of sequence -- so every data
/// packet was *accepted* before the record was. Nothing documented says it was
/// *committed to L1* before the record was, but `ETH_RXQ_OUTSTANDING_WR_CNT`
/// counts exactly the accepted-but-uncommitted writes (`EthernetTxRx.md`). Once
/// the record is visible and that count is zero, everything before it is in L1.
/// An earlier version checksummed the whole buffer on both ends instead, which
/// cost ~3.75 us per KiB and held the mover to ~195 MB/s. The host, on the
/// sending chip, learns of delivery from [`ACKED`], and never has to talk to the
/// other chip.
pub mod mover {
    use super::MAILBOX_BASE as M;

    /// This tile's raw NoC #0 coordinate, written by the host before release:
    /// core identity is not discoverable at run time.
    pub const MY_X: u64 = M + 0x10;
    pub const MY_Y: u64 = M + 0x14;
    /// Nonzero: wait for the RX queue's outstanding writes to drain before
    /// forwarding. Set by the host on silicon; zero on ttsim, which commits RX
    /// writes synchronously and does not decode the counter (row 62).
    pub const LANDING_WAIT: u64 = M + 0x18;
    /// Nonzero: record each step of a send and a receive in [`TRACE_RING`],
    /// stamped by E1's own cycle counter (an Ethernet tile has no
    /// timestamper). Zeroed at start with the rest of the mailbox.
    pub const TRACE: u64 = M + 0x1C;
    /// Events recorded so far. The host zeroes it to empty the ring; the
    /// mover stops recording when the ring is full rather than wrapping.
    pub const TRACE_COUNT: u64 = M + 0x20;

    /// Send descriptor. `SEND_SEQ` is written last and is nonzero.
    pub const SEND_SEQ: u64 = M + 0x40;
    pub const SEND_SRC_X: u64 = M + 0x44;
    pub const SEND_SRC_Y: u64 = M + 0x48;
    pub const SEND_SRC_ADDR: u64 = M + 0x4C;
    pub const SEND_LEN: u64 = M + 0x50;
    pub const SEND_DST_X: u64 = M + 0x54;
    pub const SEND_DST_Y: u64 = M + 0x58;
    pub const SEND_DST_ADDR: u64 = M + 0x5C;

    /// The last `SEND_SEQ` whose data and record were handed to the link.
    pub const SENT: u64 = M + 0x80;
    /// The last sequence number the partner acknowledged, after forwarding.
    pub const ACKED: u64 = M + 0x84;
    /// Nonzero if the mover gave up; see [`error`].
    pub const ERROR: u64 = M + 0x88;
    /// The last inbox sequence number this tile forwarded.
    pub const RECEIVED: u64 = M + 0x8C;

    /// Where the partner's record lands: eight words, `seq` in word 0 *and*
    /// word 7, so a record whose two 16-byte halves have not both arrived is
    /// not mistaken for a whole one.
    pub const INBOX: u64 = M + 0x100;
    /// Where the partner's acknowledgement lands: `seq` in word 0.
    pub const ACK: u64 = M + 0x140;
    /// Local staging for the outgoing record and acknowledgement. The TX queue
    /// may re-read them for resends, so each is only rewritten after the next
    /// handshake has proved the last one arrived.
    pub const RECORD_STAGE: u64 = M + 0x180;
    pub const ACK_STAGE: u64 = M + 0x1C0;

    pub const RECORD_BYTES: usize = 32;
    /// Words of a record: seq, len, dst x, dst y, dst addr, signal (word 5,
    /// [`SIGNAL_VALID`]; zero for a host-posted send), signal address, seq.
    pub const RECORD_WORDS: usize = 8;

    /// "No tile": in `SEND_SRC_X`, the data is already in [`TX_STAGE`]; in
    /// `SEND_DST_X`, leave it in [`RX_LAND`].
    pub const NO_TILE: u32 = 0xFF;

    /// Outgoing data, and the landing zone for the partner's.
    pub const TX_STAGE: u64 = 0x2_0000;
    pub const RX_LAND: u64 = 0x4_0000;
    /// Largest single transfer.
    pub const MAX_LEN: u32 = 0x2_0000;
    /// Largest single TT-link command the mover issues. Conservative: 4 KiB
    /// is what the host-driven gates measured, and nothing documents a limit.
    pub const TT_LINK_CHUNK: u32 = 0x4000;

    /// The trace ring: [`TRACE_EVENTS`] records of [`TRACE_RECORD_BYTES`],
    /// each `[event, seq, cycles, 0]`: E1's 32-bit
    /// `cycle`, which wraps (every ~3.2 s), so compare with `wrapping_sub`. In the transfer buffers,
    /// past `RX_LAND`.
    pub const TRACE_RING: u64 = 0x6_0000;
    pub const TRACE_EVENTS: u32 = 1024;
    pub const TRACE_RECORD_BYTES: u64 = 16;

    /// What the mover records ([`TRACE`]), in the order a send and its
    /// receive pass through them.
    pub mod event {
        /// The sender saw a new send descriptor.
        pub const SEND_PICKUP: u32 = 1;
        /// The sender's NoC read of the Tensix source into `TX_STAGE` landed
        /// (only for a Tensix source).
        pub const NOC_IN_DONE: u32 = 2;
        /// The data's TT-link commands have all been latched by the TX queue.
        pub const DATA_SENT: u32 = 3;
        /// The record's TT-link command has been latched; `SENT` follows.
        pub const RECORD_SENT: u32 = 4;
        /// The receiver saw a whole new record.
        pub const RECORD_SEEN: u32 = 5;
        /// The receiver's RX queue had no writes outstanding: the data is in
        /// its L1.
        pub const LANDED: u32 = 6;
        /// The receiver's NoC write into the Tensix destination completed
        /// (only for a Tensix destination).
        pub const NOC_OUT_DONE: u32 = 7;
        /// The receiver's acknowledgement has been latched by its TX queue.
        pub const ACK_SENT: u32 = 8;
        /// The sender saw the acknowledgement arrive.
        pub const ACK_SEEN: u32 = 9;
        /// Not traced, a [`super::queue::PHASE`] only: reading a remote
        /// doorbell over the NoC.
        pub const DOORBELL: u32 = 10;
    }

    /// `ERROR` codes.
    pub mod error {
        /// A descriptor with a length that is zero, not a multiple of 16, or
        /// over [`super::MAX_LEN`].
        pub const LENGTH: u32 = 1;
        /// A Tensix address not 16-byte aligned (the NoC copy needs it
        /// congruent with the 16-aligned staging buffers).
        pub const ALIGNMENT: u32 = 2;
        /// The RX queue never reported its writes committed.
        pub const LANDING: u32 = 3;
        /// A record's [`super::SIGNAL_SELF`] signal named a word other than
        /// [`super::queue::READY`].
        pub const SIGNAL: u32 = 4;
        /// A NoC wait outlasted its bound ([`super::queue::NOC_STUCK`] holds
        /// what was still outstanding, [`super::queue::PHASE`] the step).
        pub const NOC: u32 = 5;
        /// The NoC request initiator stayed busy (`NOC_CMD_CTRL` bit 0) past
        /// its bound: a request never taken.
        pub const NOC_CMD: u32 = 6;
        /// The TX queue stayed busy (`STATUS.cmd_ongoing`) past its bound: the
        /// link not taking a command (a retrain, a link down).
        pub const LINK: u32 = 7;
        /// At start, E1's transaction ID already had requests outstanding on
        /// its NIU, left by an earlier image held in reset mid-request
        /// ([`super::queue::NOC_STUCK`] holds the count).
        pub const NOC_INHERITED: u32 = 8;
    }

    /// Record word 5: the receiver's signal once the data is written
    /// ([`queue`]). Zero (every host-posted send): none.
    pub const SIGNAL_VALID: u32 = 1 << 31;
    /// With [`SIGNAL_VALID`]: add one to the word at record word 6 in the
    /// receiving E1's own mailbox page, not over the NoC (an E1's own
    /// doorbell, [`queue::READY`]).
    pub const SIGNAL_SELF: u32 = 1 << 30;

    /// Pack a signal's target for record word 5: a NoC #0 coordinate on the
    /// receiving chip.
    pub const fn signal_word(x: u8, y: u8) -> u32 {
        SIGNAL_VALID | x as u32 | (y as u32) << 8
    }

    /// Queue mode: transfers the *device* starts, with no host write per
    /// transfer (`docs/plans/tensor-parallelism.md`, T1).
    ///
    /// The host loads a list of transfers into [`queue::LIST`] and sets
    /// [`queue::LEN`]. Transfer `n` (counting from 1, entry
    /// `(n - 1 - BASE) % LEN`)
    /// is sent once the **doorbell** has reached `n`, compared modulo 2^32 as
    /// a barrier's counter, and once every earlier send this E1 made has been
    /// acknowledged (the partner has one landing buffer). The doorbell is
    /// [`queue::READY`] in this mailbox when [`queue::DOORBELL_X`] is
    /// [`NO_TILE`], otherwise the word at that coordinate and
    /// [`queue::DOORBELL_ADDR`] in another tile's L1 on this chip, read over
    /// the NoC: a Tensix credit word the producing card's movers add to
    /// (`dm::op::CREDIT`).
    ///
    /// The receiver, once the data is written and the NoC has acknowledged
    /// it, adds one to the entry's signal word: a word in a tile's L1 on its
    /// chip by a NoC atomic increment (a consumer's `dm::op::WAIT_CREDIT` waits
    /// on it), or with [`SIGNAL_SELF`] a word of its own queue (its own
    /// [`queue::READY`], for a chain of E1s with nothing else in the loop).
    ///
    /// [`queue::LIMIT`], when nonzero, is the last transfer this E1 may send: a
    /// host's bound on a run. Queue mode and host-posted sends do not mix in
    /// one start of the mover (their sequence numbers would collide).
    pub mod queue {
        use super::M;

        /// Entries in [`LIST`]; zero is queue mode off.
        pub const LEN: u64 = M + 0x200;
        /// The local doorbell.
        pub const READY: u64 = M + 0x204;
        /// A remote doorbell's NoC #0 coordinate and L1 address, or
        /// [`super::NO_TILE`] in `DOORBELL_X` for [`READY`].
        pub const DOORBELL_X: u64 = M + 0x208;
        pub const DOORBELL_Y: u64 = M + 0x20C;
        pub const DOORBELL_ADDR: u64 = M + 0x210;
        /// Transfers sent so far (written by E1).
        pub const ISSUED: u64 = M + 0x214;
        /// See the module; zero: no bound.
        pub const LIMIT: u64 = M + 0x218;
        /// Signals this E1 has made as a receiver (written by E1).
        pub const SIGNALLED: u64 = M + 0x21C;
        /// [`ISSUED`] when the list was loaded: transfer `n` is entry
        /// `(n - 1 - BASE) % LEN`, so a list reloaded while the queue is idle
        /// starts at its first entry and the doorbell's count runs on.
        pub const BASE: u64 = M + 0x224;
        /// Where an atomic increment's old value lands (a 16-byte unit).
        pub const ATOMIC_RETURN: u64 = M + 0x230;
        /// Where a remote doorbell's 16-byte unit lands when read.
        pub const POLL: u64 = M + 0x240;
        /// Diagnostics (`docs/plans/tensor-parallelism.md`, the F2 stalls),
        /// written by E1, read by `Mover::state`. The step the loop is in: a
        /// [`super::event`] code, 0 between steps.
        pub const PHASE: u64 = M + 0x250;
        /// Requests still outstanding when a NoC wait gave up
        /// ([`super::error::NOC`]).
        pub const NOC_STUCK: u64 = M + 0x254;
        /// The old value the last signal's atomic increment returned.
        pub const LAST_OLD: u64 = M + 0x258;
        /// Signals whose returned old value was not the previous one plus
        /// one: where this E1 is a word's only incrementer, an increment lost
        /// (the old value repeats) or a write over the word by someone else.
        pub const ANOMALIES: u64 = M + 0x25C;
        /// The first anomaly: the previous old value and the one returned.
        pub const ANOMALY_PREV: u64 = M + 0x260;
        pub const ANOMALY_OLD: u64 = M + 0x264;
        /// Which NoC E1 issues every request on, set by the host before E1
        /// starts: 0 NoC #0, 1 NoC #1. Base firmware on E0 uses NoC #0
        /// concurrently on Blackhole (tt-metal `active_erisc.cc:239-244`,
        /// `erisc_datamover_builder.hpp:250-253`), so a user E1 belongs on
        /// NoC #1 (`docs/learnings/tt-metal-ethernet-review.md` H1).
        pub const NOC: u64 = M + 0x268;
        /// Nonzero: finish the step in hand, issue no more requests, set
        /// [`QUIESCED`] and keep only the heartbeat. The host asks before it
        /// holds E1 in reset, so no request is ever in flight across a reset
        /// (the NIU's outstanding count is the NIU's, not the core's).
        pub const QUIESCE: u64 = M + 0x26C;
        pub const QUIESCED: u64 = M + 0x270;
        /// The end of the words the host zeroes at start.
        pub const END: u64 = M + 0x280;

        /// The list: [`MAX`] entries of [`ENTRY_BYTES`], after the trace ring.
        pub const LIST: u64 = 0x6_4000;
        pub const ENTRY_BYTES: u64 = 32;
        pub const MAX: u32 = ((PIECES - LIST) / ENTRY_BYTES) as u32;

        /// A **vectored** entry (`src_xy` and `dst_xy` both [`VECTORED`]):
        /// `src_addr` is its first piece in [`PIECES`], `dst_addr` its piece
        /// count, `len` the bytes of the stage its data takes. The sender
        /// NoC-reads every piece into its stage offset, all in flight at
        /// once, appends the pieces themselves after the data, and sends the
        /// whole stage as one transfer; the receiver writes each piece from
        /// its offset in the landing buffer to its destination, all in flight
        /// at once, then signals. One transfer, one acknowledgement, for a
        /// tensor whose tiles lie in many channels.
        pub const VECTORED: u32 = 0xFE;
        /// The pieces vectored entries name: [`PIECES_MAX`] of
        /// [`PIECE_BYTES`], each `[src_xy, src_addr, stage_off, len, dst_xy,
        /// dst_addr, 0, 0]`. `stage_off` is the piece's offset in the stage
        /// (and in the partner's landing buffer), which the host sets
        /// congruent with `src_addr` mod 64 (a GDDR read's rule) and
        /// 16-aligned; `len` a nonzero multiple of 16.
        pub const PIECES: u64 = 0x6_8000;
        pub const PIECE_BYTES: u64 = 32;
        pub const PIECES_MAX: u32 = ((crate::eth::BUFFERS.end - PIECES) / PIECE_BYTES) as u32;
        /// Byte offsets of a piece's words.
        pub const PIECE_SRC_XY: u64 = 0;
        pub const PIECE_SRC_ADDR: u64 = 4;
        pub const PIECE_STAGE_OFF: u64 = 8;
        pub const PIECE_LEN: u64 = 12;
        pub const PIECE_DST_XY: u64 = 16;
        pub const PIECE_DST_ADDR: u64 = 20;

        /// Byte offsets of an entry's words: `[src_xy, src_addr, dst_xy,
        /// dst_addr, len, signal, signal_addr, 0]`. An `xy` is [`xy`];
        /// [`super::NO_TILE`] as `x` is the staging buffer (a source) or the
        /// landing buffer (a destination); `signal` is record word 5 (zero,
        /// [`super::signal_word`], or [`super::SIGNAL_VALID`] `|`
        /// [`super::SIGNAL_SELF`]).
        pub const SRC_XY: u64 = 0;
        pub const SRC_ADDR: u64 = 4;
        pub const DST_XY: u64 = 8;
        pub const DST_ADDR: u64 = 12;
        pub const LENGTH: u64 = 16;
        pub const SIGNAL: u64 = 20;
        pub const SIGNAL_ADDR: u64 = 24;

        pub const fn xy(x: u8, y: u8) -> u32 {
            x as u32 | (y as u32) << 8
        }

        /// Whether `addr` is a word an E1 may signal in its own mailbox
        /// ([`super::SIGNAL_SELF`]): [`READY`] only, never the handshake's.
        pub const fn is_self_signal_word(addr: u64) -> bool {
            addr == READY
        }
    }

    // The layout stays inside the mailbox page and the customer buffers, and
    // every TT-link address is 16-byte aligned -- checked at compile time.
    const _: () = {
        assert!(queue::LEN >= ACK_STAGE + 16);
        assert!(queue::END <= super::BUFFERS.start);
        assert!(queue::ATOMIC_RETURN % 16 == 0 && queue::POLL % 16 == 0);
        assert!(queue::LIST >= TRACE_RING + TRACE_EVENTS as u64 * TRACE_RECORD_BYTES);
        assert!(queue::LIST + queue::MAX as u64 * queue::ENTRY_BYTES <= queue::PIECES);
        assert!(
            queue::PIECES + queue::PIECES_MAX as u64 * queue::PIECE_BYTES <= super::BUFFERS.end
        );
        assert!(ACK_STAGE + 16 <= super::BUFFERS.start);
        assert!(RX_LAND + MAX_LEN as u64 <= super::BUFFERS.end);
        assert!(TX_STAGE + MAX_LEN as u64 <= RX_LAND);
        assert!(RX_LAND + MAX_LEN as u64 <= TRACE_RING);
        assert!(TRACE_RING + TRACE_EVENTS as u64 * TRACE_RECORD_BYTES <= super::BUFFERS.end);
        assert!(TRACE_COUNT + 4 <= SEND_SEQ);
        assert!(INBOX % 16 == 0 && ACK % 16 == 0 && RECORD_STAGE % 16 == 0);
        assert!(ACK_STAGE % 16 == 0 && TX_STAGE % 16 == 0 && RX_LAND % 16 == 0);
    };
}
