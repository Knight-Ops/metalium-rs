//! Several cards as one mesh: a session on each card, on as many
//! tiles as the caller opened it with (every tile, for a model), joined by
//! card-to-card transfers the devices start themselves
//! (`docs/guide/multi-card.md`).
//!
//! **What joins the cards.** Two cards are neighbours; more are a ring
//! ([`RingTopology`]). Between neighbours is a lane each way, with its own
//! Ethernet link and E1 mover in queue mode ([`crate::link`], `tt_isa::eth::mover::queue`), so
//! each E1 only sends or only receives. An exchange ([`Mesh::move_into`]; on a
//! pair, [`Mesh::exchange`]) loads each sender's list with the
//! tiles of its card's tensor and the receiving card's slots for them, then
//! enqueues one op on each card: a list of three entries a neighbour, the
//! first neighbour's on unit 0, a second's on unit 1:
//!
//! 1. `CREDIT` the card's doorbell word by the number of transfers it sends: the
//!    op follows the producer's barrier, so its tensor is in GDDR; E1 reads the
//!    word over the NoC and sends;
//! 2. `WAIT_CREDIT` on the card's arrival word for the transfers it receives:
//!    the neighbour's E1 adds one by a NoC atomic after each transfer's data;
//! 3. `CREDIT` the arrival word back down by the same count, so every exchange
//!    (and every replay of a trace of them) waits for its own counts.
//!
//! The op's barrier then orders every later op on the card after the data.
//! The host loads lists and enqueues; it moves no tensor data and waits for no
//! transfer. A trace captures the ops; its replay reloads each sender's list
//! with the capture's transfers, in order ([`Mesh::replay`]).
//!
//! **Bit for bit.** A transfer copies tile slots; nothing is added. A product
//! split along `N` and joined by an exchange is the single card's product.
//!
//! **Words.** A neighbour's unit holds its two words, credit words
//! [`BELL`] and [`ARRIVED`] (`tt_isa::dm::credit_word`), above the ones the
//! session's ops use (`tile_op::reuse`, 0-5).

use tt_device::{Transport, Window};
use tt_isa::noc::{Noc0, NocCoord};

use crate::codec::{Reader, Writer};
use crate::graph::OpDesc;
use crate::link::{
    Dest, Dir, Doorbell, Entry, Link, LinkError, Mover, Piece, QueueStream, RingShape, Signal,
    Source, StreamFault, StreamStats,
};
use crate::session::Session;
use crate::tensor::{DramTensor, Step, TensorError};
use crate::trace::TraceId;

pub mod meter;
mod ring;
pub use meter::{E1Rings, ExchangeRecord, ExchangeSpans, MeteredReplay, Stages};
pub use ring::RingTopology;

/// The credit word a card's sends to a neighbour are rung by, on that neighbour's unit.
pub const BELL: u32 = 6;
/// The credit word a neighbour's transfers are counted in, on that neighbour's unit.
pub const ARRIVED: u32 = 7;
const _: () = assert!(BELL > crate::tile_op::reuse::FREED_B[1]);
const _: () = assert!(ARRIVED > crate::tile_op::reuse::FREED_B[1]);
const _: () = assert!(BELL < tt_isa::dm::CREDIT_WORDS && ARRIVED < tt_isa::dm::CREDIT_WORDS);

/// Why a mesh operation failed.
#[derive(Debug)]
pub enum MeshError {
    Link(LinkError),
    Tensor {
        card: usize,
        error: TensorError,
    },
    /// A request this mesh refuses (`why`).
    Refused(String),
    /// The cards' cables do not join them in the ring asked for: every hop
    /// that has none is named ([`RingTopology`]).
    Topology(String),
    /// A replay whose sender list was streamed ([`Mesh::replay`]) failed while
    /// its cards ran: card `card`'s sender stopped short of its transfers
    /// (`why`). Every card's exchange waits were cancelled ([`STREAM_ABORT`]),
    /// so their syncs report it rather than wait out their deadlines; the
    /// mesh's senders are not usable after it ([`MeshError::Stopped`]).
    Stream {
        card: usize,
        why: String,
    },
    /// The mesh's senders stopped at a failed streamed replay (`why`, its
    /// [`MeshError::Stream`]): an E1 was left with its doorbell ahead of what
    /// it sent, so every exchange, replay and settle is refused at once rather
    /// than wait out a deadline. Open a new mesh ([`Mesh::new`]) to exchange
    /// again.
    Stopped {
        why: String,
    },
    /// [`Mesh::new`]'s bring-up proof failed: a direction of a link did not
    /// carry a fresh payload and its acknowledgement within
    /// [`LINK_PROOF_BOUND`]. `failed` names each direction that failed and
    /// why (`link N, card X -> card Y: ...`); `ends` is every Ethernet
    /// end's TT-link receive state ([`tt_device::ethernet::TtLinkSeq`]),
    /// read on this path only. The usual cause on silicon: one card was reset
    /// apart from the other, so the two ends of a link disagree on TT-link
    /// sequence numbers and one end drops everything the other sends as a
    /// duplicate (`silicon-operating-notes.md`, "Reset both cards in one
    /// call").
    LinkProof {
        failed: Vec<String>,
        ends: String,
    },
    /// Card `card`'s sync failed and an E1 of the mesh had stopped on a record
    /// or an acknowledgement out of sequence rather than take it
    /// (`mover::error::RECORD_SEQ`, `ACK_SEQ`): usually card `card`'s own,
    /// which cancelled its exchange waits (`mover::ANOMALY_ABORT` in the abort
    /// word of the unit that faces the neighbour). `why` names the E1, its code and the numbers. The mesh's senders are not usable after it
    /// ([`MeshError::Stopped`]).
    Anomaly {
        card: usize,
        why: String,
    },
}

/// How long [`Mesh::new`] waits for every link's round trip on silicon: a
/// healthy one takes microseconds; TT-link resends a lost packet after its
/// own time-out, well within this.
pub const LINK_PROOF_BOUND: std::time::Duration = std::time::Duration::from_millis(250);
/// The same bound on the simulator, in cycles ticked.
const LINK_PROOF_TICKS: u64 = 4_000_000;
/// The bytes each direction's proof carries.
pub const LINK_PROOF_BYTES: usize = 32;

/// The code a failed streamed replay cancels every card's exchange waits with
/// (`crate::channel::cancel`, `tt_isa::dataflow::ABORT`).
pub const STREAM_ABORT: u32 = 0x5E_E1_57;

impl From<LinkError> for MeshError {
    fn from(e: LinkError) -> Self {
        MeshError::Link(e)
    }
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MeshError::Link(e) => write!(f, "{e}"),
            MeshError::Tensor { card, error } => write!(f, "card {card}: {error}"),
            MeshError::Refused(why) => write!(f, "{why}"),
            MeshError::Topology(why) => write!(f, "no ring: {why}"),
            MeshError::Stream { card, why } => {
                write!(f, "card {card}'s streamed sender list: {why}")
            }
            MeshError::Stopped { why } => write!(
                f,
                "the mesh's senders stopped at a failed streamed replay ({why}): open a new \
                 mesh (Mesh::new) to exchange again"
            ),
            MeshError::LinkProof { failed, ends } => write!(
                f,
                "{}; reset both cards in one call (cargo xtask card-reset); the {} ends: {ends}",
                failed.join("; "),
                match ends.matches("; ").count() + 1 {
                    4 => "four".to_string(),
                    n => n.to_string(),
                }
            ),
            MeshError::Anomaly { card, why } => write!(
                f,
                "card {card}'s exchanges were cancelled by its E1 ({why}): open a new mesh \
                 (Mesh::new) to exchange again"
            ),
        }
    }
}

impl std::error::Error for MeshError {}

pub type Result<T> = std::result::Result<T, MeshError>;

fn on(card: usize) -> impl Fn(TensorError) -> MeshError {
    move |error| MeshError::Tensor { card, error }
}

struct Card<T: Transport> {
    session: Session<T>,
    window: Window,
    /// The cards it has lanes to and from, at most two, in the order of the lanes. Neighbour `p`'s
    /// [`BELL`] and [`ARRIVED`] are unit `p`'s.
    peers: Vec<usize>,
    /// Those units' tiles.
    words: Vec<NocCoord<Noc0>>,
}

impl<T: Transport> Card<T> {
    /// Which of its neighbours `peer` is.
    fn side(&self, peer: usize) -> usize {
        let at = self.peers.iter().position(|&p| p == peer);
        at.expect("a lane's cards are neighbours")
    }
}

/// One direction between two neighbours, over a link of its own.
struct Lane {
    from: usize,
    to: usize,
    mover: Mover,
    /// `from`'s unit whose [`BELL`] rings it.
    bell: NocCoord<Noc0>,
    /// `to`'s unit whose [`ARRIVED`] counts what it brings.
    arrived: NocCoord<Noc0>,
    /// The doorbell count `from`'s ops ring it to, once every op enqueued so
    /// far has run: what its sender's `ISSUED` reaches when it is idle.
    rung: u32,
    /// Which mesh trace's transfers its sender's list holds, loaded when the
    /// sender was idle, so that its entries line up with every replay's
    /// transfers (`queue::BASE`): `None` after any other load.
    loaded: Option<u64>,
    /// What its sender's stream saw in the last replay that streamed its
    /// list ([`Mesh::stream_stats`]).
    streamed: Option<StreamStats>,
    /// The tensors its sender's transfers read and write, held until it is known idle
    /// ([`Mesh::settle_sender`]): a card's own queue says nothing of what the other end of its link
    /// still reads or writes, so a caller may drop them at any time. Empty for a capture's
    /// transfers, whose tensors its trace holds.
    in_flight: Vec<DramTensor>,
}

impl Lane {
    /// The two cards, the one at the link's `a` end first: the lower-numbered.
    fn ends(&self) -> [usize; 2] {
        [self.from.min(self.to), self.from.max(self.to)]
    }

    fn dir(&self) -> Dir {
        dir(self.from, self.to)
    }

    /// Its first transfer's number less one ([`Mover::start_seq`]).
    fn start_seq(&self) -> u32 {
        self.mover.start_seq(self.dir())
    }

    fn doorbell(&self) -> Doorbell {
        Doorbell::Tensix(self.bell, tt_isa::dm::credit_word(BELL))
    }

    /// Its link's end on `card`, one of its two.
    fn end_on(&self, card: usize) -> tt_isa::eth::EthTile {
        let link = self.mover.link();
        match self.ends().iter().position(|&c| c == card) {
            Some(0) => link.a,
            Some(_) => link.b,
            None => unreachable!("card {card} is not on this link"),
        }
    }

    /// What its end on `card` does.
    fn role(&self, card: usize) -> &'static str {
        if card == self.from {
            "sender"
        } else {
            "receiver"
        }
    }
}

/// The direction a lane sends in on its link.
fn dir(from: usize, to: usize) -> Dir {
    if from < to {
        Dir::AToB
    } else {
        Dir::BToA
    }
}

/// Tensors to copy from one card to a neighbour ([`Mesh::move_into`]).
#[derive(Clone, Copy)]
pub struct Move<'a> {
    pub from: usize,
    pub to: usize,
    pub sent: &'a [&'a DramTensor],
    /// On `to`, one a sent tensor, of its shape and element.
    pub into: &'a [&'a DramTensor],
}

/// Each lane's transfers recorded during a capture, with the counts the
/// cards' ops ring and wait for.
#[derive(Clone)]
struct Captured {
    /// The cards it is of.
    cards: Vec<usize>,
    lists: Vec<Vec<Entry>>,
    /// Each exchange's part of `lists`, in order ([`meter`]).
    exchanges: Vec<ExchangeRecord>,
}

impl Captured {
    fn of(cards: &[usize], lanes: usize) -> Self {
        Captured {
            cards: cards.to_vec(),
            lists: vec![Vec::new(); lanes],
            exchanges: Vec::new(),
        }
    }
}

/// Exchanges folded together: each lane's transfers, and each card's entries a neighbour, in
/// order, and its exchanged tensors (its op's description, joined).
struct Fold {
    lists: Vec<Vec<Entry>>,
    /// By lane, for [`Lane::in_flight`].
    tensors: Vec<Vec<DramTensor>>,
    entries: Vec<Vec<Vec<[u32; 8]>>>,
    descs: Vec<Option<OpDesc>>,
}

/// What an exchange's transfer rings on the card it lands on, whose words are at `words`.
fn arrived_at(words: NocCoord<Noc0>) -> Signal {
    Signal::Tensix(words, tt_isa::dm::credit_word(ARRIVED))
}

/// How [`Mesh::begin_trace_as`] opens a capture on each card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Begin {
    Plain,
    /// As a residency plan pass ([`Session::begin_trace_planning`]): each card plans its own capture,
    /// the tensors its exchanges send and receive kept in GDDR (the E1s read and write them there:
    /// `crate::residency::Graph`). Where a card makes a plan, its part of the trace is not stored
    /// and the mesh trace can only be released.
    Planning,
    /// Applying each card's last plan ([`Session::begin_trace_planned_as`], kept under the key).
    Planned(u64),
    /// Applying each card's plan kept under the key ([`Session::begin_trace_cached`]).
    Cached(u64),
}

/// A mesh trace: the session trace of each card it is of and the transfers its replay
/// sends, in order.
pub struct MeshTrace {
    /// By `captured.cards`.
    traces: Vec<TraceId>,
    captured: Captured,
    /// This mesh's number for it: which trace's transfers a sender's list holds
    /// ([`Mesh::replay`] reloads a list only when it holds another's).
    id: u64,
}

/// Two neighbouring cards or a ring of more, a session on each, and a lane each way between
/// neighbours.
pub struct Mesh<T: Transport> {
    cards: Vec<Card<T>>,
    /// A pair's lane 0 is card 0's to card 1 and lane 1 card 1's to card 0; a ring's lanes `2 p`
    /// and `2 p + 1` are card `p`'s to the next card and back.
    lanes: Vec<Lane>,
    capture: Option<Captured>,
    /// Exchanges being folded into one op a card ([`Mesh::fold_begin`]).
    fold: Option<Fold>,
    /// The next [`MeshTrace`] number.
    next_trace: u64,
    /// Why the senders stopped, after a streamed replay failed
    /// ([`MeshError::Stopped`]): `None` while they are usable.
    stopped: Option<String>,
    /// The threads that run the cards' parts of [`Mesh::each_card`] past card
    /// 0's, one a card, started on its first use on silicon and kept for the
    /// mesh's life: a thread spawned a call cost ~0.07-0.1 ms (run `1795972743`).
    workers: Vec<Worker>,
    /// The last [`Mesh::on_every`]: when each card's part returned and whether it issued, for a
    /// failure's report ([`Mesh::diagnose`]). Host clock reads only; nothing on the cards.
    last_issue: Vec<Option<(std::time::Instant, bool)>>,
    /// What the bring-up proof carried on each link ([`Mesh::link_proofs`]).
    proofs: Vec<LinkProof>,
}

/// What [`Mesh::new`]'s bring-up proof carried on one link
/// ([`Mesh::link_proofs`]): a lane's payload to its receiving card, and that
/// card's acknowledgement back.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LinkProof {
    /// The payload sent, fresh for every mesh: what landed in the
    /// receiving E1's landing buffer (`mover::RX_LAND`).
    pub nonce: [u8; LINK_PROOF_BYTES],
}

/// A forged failure of the bring-up proof, for the simulator's negative
/// controls ([`probe_link_proof`]): ttsim models neither link resets nor
/// TT-link sequence numbers (divergence rows 56, 62), so a lost direction is
/// forged on the E1s instead. Never for real work.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProofFault {
    /// Link `n`'s receiving E1 parked before the proof is rung: what its lane
    /// sends never reaches the other card's mover.
    LoseData(usize),
    /// Link `n`'s acknowledgement lost: once the receiver has the proof, the
    /// sending E1 is parked and its `ACKED` cleared, as if the
    /// acknowledgement had been dropped on the way back.
    LoseAck(usize),
    /// Link `n`'s landing buffer checked against a payload other than the one
    /// sent: a stale payload accepted in place of the proof's.
    Stale(usize),
    /// Before link `n`'s proof is posted, a whole record out of sequence
    /// (one number ahead of the next) TT-link-written from its sending tile
    /// into the receiver's inbox, as an earlier session's would land: the
    /// receiving E1 stops (`mover::error::RECORD_SEQ`), and the proof names it.
    Anomaly(usize),
}

static PROBE_PROOF_FAULT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Forge `fault` in every later [`Mesh::new`] of this process (`None`: none).
#[doc(hidden)]
pub fn probe_link_proof(fault: Option<ProofFault>) {
    let v = match fault {
        None => 0,
        Some(ProofFault::LoseData(n)) => 0x100 | n as u32,
        Some(ProofFault::LoseAck(n)) => 0x200 | n as u32,
        Some(ProofFault::Stale(n)) => 0x300 | n as u32,
        Some(ProofFault::Anomaly(n)) => 0x400 | n as u32,
    };
    PROBE_PROOF_FAULT.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn proof_fault() -> Option<ProofFault> {
    let v = PROBE_PROOF_FAULT.load(std::sync::atomic::Ordering::Relaxed);
    let n = (v & 0xFF) as usize;
    match v >> 8 {
        1 => Some(ProofFault::LoseData(n)),
        2 => Some(ProofFault::LoseAck(n)),
        3 => Some(ProofFault::Stale(n)),
        4 => Some(ProofFault::Anomaly(n)),
        _ => None,
    }
}

/// A payload no earlier proof carried, on any card, in any process: the
/// host's clock, the process, a count of this process's proofs and the link,
/// spread over [`LINK_PROOF_BYTES`] (SplitMix64). What a stale packet an old
/// partner resends cannot hold.
fn fresh_nonce(link: usize) -> [u8; LINK_PROOF_BYTES] {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut x = clock
        ^ (u64::from(std::process::id()) << 40)
        ^ count.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (link as u64) << 32;
    let mut out = [0u8; LINK_PROOF_BYTES];
    for chunk in out.chunks_exact_mut(8) {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    out
}

/// One link's proof as the host reads it: its sender and its
/// receiver (`mover` mailbox words).
#[derive(Copy, Clone, Debug, Default)]
struct ProofRead {
    /// The proof's sequence number (what its post returned).
    want: u32,
    sent: u32,
    acked: u32,
    sender_error: u32,
    received: u32,
    receiver_error: u32,
}

impl ProofRead {
    /// The proof's record went, arrived and was acknowledged.
    fn done(&self) -> bool {
        self.sent == self.want && self.acked == self.want && self.received == self.want
    }
}

/// A job for [`Worker`]: one card's part of one [`Mesh::each_card`], its
/// borrows' lifetimes erased (see [`fan`]).
type Job = Box<dyn FnOnce() + Send + 'static>;

/// One persistent thread that runs jobs one at a time and reports each one's
/// end (a panic included) on `done`.
struct Worker {
    jobs: Option<std::sync::mpsc::Sender<Job>>,
    done: std::sync::mpsc::Receiver<std::thread::Result<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    /// Card `card`'s.
    fn spawn(card: usize) -> Worker {
        let (jobs, rx) = std::sync::mpsc::channel::<Job>();
        let (tx, done) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name(format!("mesh card {card}"))
            .spawn(move || {
                for job in rx {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    if tx.send(r).is_err() {
                        return;
                    }
                }
            })
            .expect("a mesh card's thread");
        Worker {
            jobs: Some(jobs),
            done,
            thread: Some(thread),
        }
    }
}

/// `f(c, items[c])` for every item at once: the first on this thread, item `c` on
/// `workers[c - 1]`; the results, in order. A panic in any is raised here once
/// all have ended.
fn fan<A: Send, R: Send>(
    workers: &[Worker],
    items: &mut [&mut A],
    f: &(impl Fn(usize, &mut A) -> R + Sync),
) -> Vec<R> {
    let Some((first, rest)) = items.split_first_mut() else {
        return Vec::new();
    };
    assert!(
        workers.len() >= rest.len(),
        "a worker an item past the first"
    );
    let mut others: Vec<Option<R>> = rest.iter().map(|_| None).collect();
    let r0 = {
        // Dropped before `others`, on every path out of this block.
        let mut joined: Vec<Joined> = Vec::with_capacity(rest.len());
        for (i, ((worker, item), slot)) in workers.iter().zip(rest).zip(&mut others).enumerate() {
            let item: &mut A = item;
            let job: Box<dyn FnOnce() + Send + '_> = Box::new(move || *slot = Some(f(i + 1, item)));
            // SAFETY: the job borrows its item, its slot of `others` and `f` for this call
            // only. `joined` waits, on every path out of this block (a panic in the first
            // part or in a later send included, through its `Drop`), until the worker has run
            // the job and dropped it, so no borrow outlives what it borrows; and nothing else
            // touches them meanwhile (each job has its own item and slot, the first part
            // `first` only). The scoped-thread pattern, with threads kept instead of spawned a
            // call.
            let job: Job = unsafe { std::mem::transmute(job) };
            let jobs = worker.jobs.as_ref().expect("a live worker");
            jobs.send(job).expect("a mesh card's thread");
            joined.push(Joined {
                done: &worker.done,
                finished: false,
            });
        }
        let r0 = f(0, first);
        let mut panicked = None;
        for j in &mut joined {
            if let Err(panic) = j.wait() {
                panicked.get_or_insert(panic);
            }
        }
        if let Some(panic) = panicked {
            std::panic::resume_unwind(panic);
        }
        r0
    };
    let others = others.into_iter().map(|r| r.expect("every part ran"));
    std::iter::once(r0).chain(others).collect()
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel ends the thread's loop.
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Waits, when dropped, for the job a [`Worker`] was sent: what makes the
/// job's borrows sound, on every path out of [`fan`] (a panic in card 0's
/// part included).
struct Joined<'a> {
    done: &'a std::sync::mpsc::Receiver<std::thread::Result<()>>,
    /// The job's end has been received.
    finished: bool,
}

impl Joined<'_> {
    /// The job's end, once: a panic in it, or the thread gone, as `Err`.
    fn wait(&mut self) -> std::thread::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        self.done
            .recv()
            .unwrap_or_else(|_| Err(Box::new("a mesh card's thread is gone")))
    }
}

impl Drop for Joined<'_> {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

/// A word read for a failure's report.
fn word<T: Transport>(
    d: &mut tt_device::Device<T>,
    window: &Window,
    at: NocCoord<Noc0>,
    addr: u64,
) -> String {
    let read = d.read32(window, at, addr);
    read.map_or_else(|_| "?".to_string(), |v| format!("{v:#x}"))
}

/// `v[i]` and `v[j]`, `i < j`.
fn two<X>(v: &mut [X], i: usize, j: usize) -> (&mut X, &mut X) {
    let (left, right) = v.split_at_mut(j);
    (&mut left[i], &mut right[0])
}

/// A pair's array.
fn pair<X>(v: Vec<X>) -> [X; 2] {
    let Ok(two) = v.try_into() else {
        unreachable!("a pair has two cards")
    };
    two
}

impl<T: Transport> Mesh<T> {
    /// Join two sessions with GDDR enabled (`Session::enable_dram`), card 0's
    /// and card 1's, over two links with card 0 at each one's `a` end: start
    /// `e1_image` (the `eth_e1` mover) on both ends of both, and zero each
    /// card's mesh words.
    pub fn new(sessions: [Session<T>; 2], links: [Link; 2], e1_image: &[u8]) -> Result<Self> {
        Self::new_on(sessions, links, e1_image, tt_isa::noc::niu::Niu::Noc1)
    }

    /// [`Mesh::new`], the E1s issuing every NoC request on `niu`
    /// (`Mover::start_on`: NoC #1, the default; NoC #0 is refused on silicon).
    pub fn new_on(
        sessions: [Session<T>; 2],
        links: [Link; 2],
        e1_image: &[u8],
        niu: tt_isa::noc::niu::Niu,
    ) -> Result<Self> {
        if links[0].a == links[1].a || links[0].b == links[1].b {
            return Err(MeshError::Refused(
                "the two directions need two different links".into(),
            ));
        }
        let lanes = [(0, 1, links[0]), (1, 0, links[1])];
        Self::start(sessions.into(), &lanes, e1_image, niu)
    }

    /// Join `sessions`, two or more with GDDR enabled, as `topology` found their cards cabled:
    /// `e1_image` (the `eth_e1` mover) is started on both ends of a link each way between
    /// neighbours, and each card's mesh words are zeroed. A card of more than two needs two tiles.
    pub fn new_ring(
        sessions: Vec<Session<T>>,
        topology: &RingTopology,
        e1_image: &[u8],
    ) -> Result<Self> {
        if sessions.len() != topology.cards().len() {
            return Err(MeshError::Refused(format!(
                "{} sessions for a ring of {} cards",
                sessions.len(),
                topology.cards().len()
            )));
        }
        let lanes = topology.lanes();
        Self::start(sessions, &lanes, e1_image, tt_isa::noc::niu::Niu::Noc1)
    }

    /// `lanes`: from, to and the link, the lower-numbered card at its `a` end, no Ethernet tile on
    /// two.
    fn start(
        sessions: Vec<Session<T>>,
        lanes: &[(usize, usize, Link)],
        e1_image: &[u8],
        niu: tt_isa::noc::niu::Niu,
    ) -> Result<Self> {
        let n = sessions.len();
        let cards = sessions.into_iter().enumerate().map(|(c, mut session)| {
            let window = session
                .device()
                .alloc_window(tt_device::tlb::WindowKind::TwoMib)
                .map_err(LinkError::from)?;
            let mut peers = Vec::new();
            for &(from, to, _) in lanes {
                let peer = match c {
                    _ if c == from => to,
                    _ if c == to => from,
                    _ => continue,
                };
                if !peers.contains(&peer) {
                    peers.push(peer);
                }
            }
            debug_assert!(peers.len() <= 2, "a line's or a ring's card");
            let mut words = session.tiles();
            if words.len() < peers.len() {
                return Err(MeshError::Refused(format!(
                    "card {c} has {} neighbours, each with a tile of its own to count on, and \
                     computes on {}",
                    peers.len(),
                    words.len()
                )));
            }
            words.truncate(peers.len());
            Ok(Card {
                session,
                window,
                peers,
                words,
            })
        });
        // From here a failure drops the mesh, which parks every E1 it started.
        let mut mesh = Mesh {
            cards: cards.collect::<Result<Vec<_>>>()?,
            lanes: Vec::with_capacity(lanes.len()),
            capture: None,
            fold: None,
            next_trace: 0,
            stopped: None,
            workers: Vec::new(),
            last_issue: vec![None; n],
            proofs: Vec::new(),
        };
        for &(from, to, link) in lanes {
            let (a, b) = two(&mut mesh.cards, from.min(to), from.max(to));
            let mover = Mover::start_one_way(
                a.session.device(),
                &a.window,
                b.session.device(),
                &b.window,
                link,
                e1_image,
                niu,
                dir(from, to),
                LINK_WINDOW,
            )?;
            let words = |c: usize, peer| mesh.cards[c].words[mesh.cards[c].side(peer)];
            mesh.lanes.push(Lane {
                from,
                to,
                bell: words(from, to),
                arrived: words(to, from),
                mover,
                rung: 0,
                loaded: None,
                streamed: None,
                in_flight: Vec::new(),
            });
        }
        mesh.prove_links()?;
        for c in &mut mesh.cards {
            for (&tile, w) in (c.words.iter()).flat_map(|t| [(t, BELL), (t, ARRIVED)]) {
                c.session
                    .device()
                    .write_fenced(
                        &c.window,
                        tile,
                        u64::from(tt_isa::dm::credit_word(w)),
                        &[0; 16],
                    )
                    .map_err(LinkError::from)?;
            }
        }
        Ok(mesh)
    }

    /// How many cards it has.
    #[allow(clippy::len_without_is_empty)] // Never fewer than two.
    pub fn len(&self) -> usize {
        self.cards.len()
    }

    /// The cards that card `c` exchanges with directly.
    pub fn neighbours(&self, c: usize) -> &[usize] {
        &self.cards[c].peers
    }

    /// The lane from one card to another, if they are neighbours.
    fn lane(&self, from: usize, to: usize) -> Option<usize> {
        self.lanes.iter().position(|l| (l.from, l.to) == (from, to))
    }

    /// What the bring-up proof carried on each link, a lane each: on a pair,
    /// `[s]` is card `s`'s payload to the other card.
    pub fn link_proofs(&self) -> Vec<LinkProof> {
        self.proofs.clone()
    }

    /// The bring-up proof, before the first exchange can be issued: both
    /// directions of every link carry a checked round trip. Each sender sends
    /// one transfer of a payload no earlier proof carried ([`fresh_nonce`])
    /// from its staging buffer to the receiver's landing buffer through
    /// today's E1 protocol (a host-posted send, [`Mover::post`]: no firmware
    /// change), and the receiver acknowledges it over the same link the other
    /// way. Passed when, for every link within [`LINK_PROOF_BOUND`], the
    /// sender's record arrived, its acknowledgement came back and the landing
    /// buffer holds the payload; refused otherwise, naming each direction that
    /// failed and every end's TT-link receive state
    /// ([`MeshError::LinkProof`]). The exchanges' queues number their sends on
    /// from the proof's (`Mover::load_entries`); their doorbell counts
    /// (`queue::ISSUED`, [`Card::rung`]) are untouched.
    ///
    /// What it catches (silicon, 2026-12-20): after one card's reset apart
    /// from the other, a link's two ends disagree on TT-link sequence numbers;
    /// one drops everything the other sends as a duplicate yet acknowledges
    /// it, so nothing is resent and the first exchange would wait forever.
    fn prove_links(&mut self) -> Result<()> {
        let fault = proof_fault();
        let begun = std::time::Instant::now();
        let n = self.lanes.len();
        let nonces: Vec<_> = (0..n).map(fresh_nonce).collect();
        if let Some(ProofFault::Anomaly(l)) = fault {
            self.forge_record(l)?;
        }
        let mut want = Vec::with_capacity(n);
        if let Some(ProofFault::LoseData(n)) = fault {
            let r = self.lanes[n].to;
            let end = self.lanes[n].end_on(r);
            let c = &mut self.cards[r];
            c.session
                .device()
                .park_e1(&c.window, end)
                .map_err(LinkError::from)?;
        }
        for (lane, nonce) in self.lanes.iter_mut().zip(&nonces) {
            let dir = lane.dir();
            let (c, m) = (&mut self.cards[lane.from], &mut lane.mover);
            let d = c.session.device();
            m.stage(d, &c.window, dir, nonce)?;
            want.push(m.post(
                d,
                &c.window,
                dir,
                Source::Staged,
                Dest::Landed,
                LINK_PROOF_BYTES as u32,
            )?);
        }
        let simulated = self.cards[0].session.device().transport().is_simulated();
        let started = std::time::Instant::now();
        let mut ticks = 0u64;
        let mut ack_lost = false;
        // When the host first saw each link's round trip done.
        let mut passed: Vec<Option<std::time::Duration>> = vec![None; n];
        let reads = loop {
            let reads = want.iter().enumerate();
            let reads = reads.map(|(l, &want)| self.proof_read(l, want));
            let reads: Vec<_> = reads.collect::<Result<_>>()?;
            for (p, r) in passed.iter_mut().zip(&reads) {
                if p.is_none() && r.done() {
                    *p = Some(begun.elapsed());
                }
            }
            if let Some(ProofFault::LoseAck(n)) = fault {
                if !ack_lost && reads[n].received == want[n] {
                    ack_lost = true;
                    let from = self.lanes[n].from;
                    let end = self.lanes[n].end_on(from);
                    let before = self.lanes[n].start_seq();
                    let c = &mut self.cards[from];
                    let d = c.session.device();
                    d.park_e1(&c.window, end).map_err(LinkError::from)?;
                    d.write32(&c.window, end.coord(), tt_isa::eth::mover::ACKED, before)
                        .map_err(LinkError::from)?;
                    let _ = d
                        .read32(&c.window, end.coord(), tt_isa::eth::mover::ACKED)
                        .map_err(LinkError::from)?;
                    continue;
                }
            }
            let failed = reads
                .iter()
                .any(|r| r.sender_error != 0 || r.receiver_error != 0);
            if reads.iter().all(ProofRead::done) || failed {
                break reads;
            }
            let expired = if simulated {
                ticks > LINK_PROOF_TICKS
            } else {
                started.elapsed() > LINK_PROOF_BOUND
            };
            if expired {
                break reads;
            }
            let d = self.cards[0].session.device();
            d.tick(tt_device::core_control::CYCLES_PER_POLL);
            ticks += u64::from(tt_device::core_control::CYCLES_PER_POLL);
        };
        let bound = if simulated {
            format!("{LINK_PROOF_TICKS} simulated cycles")
        } else {
            format!("{} ms", LINK_PROOF_BOUND.as_millis())
        };
        let mut failed = Vec::new();
        for (s, r) in reads.iter().enumerate() {
            let (x, y) = (self.lanes[s].from, self.lanes[s].to);
            if r.sender_error != 0 || r.receiver_error != 0 {
                let (card, code) = if r.sender_error != 0 {
                    (x, r.sender_error)
                } else {
                    (y, r.receiver_error)
                };
                let numbers = self.anomaly_numbers(s, card, code);
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: card {card}'s E1 mover gave up with code \
                     {code} ({}){numbers}",
                    tt_isa::eth::mover::error::name(code)
                ));
            } else if r.sent != r.want {
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: card {x}'s E1 sent nothing within {bound}"
                ));
            } else if r.received != r.sent {
                let why = self.arrival(s, y);
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: {why}; the proof did not arrive within \
                     {bound} (card {y}'s E1 received {}, card {x}'s sent {})",
                    r.received, r.sent
                ));
            } else if r.acked != r.sent {
                let why = self.arrival(s, x);
                failed.push(format!(
                    "link {s}, card {y} -> card {x}: {why}; card {y}'s acknowledgement of the \
                     proof did not arrive within {bound} (card {x}'s E1 acked {} of {})",
                    r.acked, r.sent
                ));
            } else {
                let mut landed = [0u8; LINK_PROOF_BYTES];
                let (c, lane) = (&mut self.cards[y], &self.lanes[s]);
                (lane.mover).landed(c.session.device(), &c.window, lane.dir(), &mut landed)?;
                let mut want = nonces[s];
                if fault == Some(ProofFault::Stale(s)) {
                    want[0] ^= 1;
                }
                if landed != want {
                    let why = self.arrival(s, y);
                    failed.push(format!(
                        "link {s}, card {x} -> card {y}: a stale payload landed in place of the \
                         proof's ({why})"
                    ));
                }
            }
        }
        if !failed.is_empty() {
            let ends = self.ends_seq();
            let e = MeshError::LinkProof { failed, ends };
            eprintln!("mesh bring-up: {e}");
            return Err(e);
        }
        let proofs = nonces.into_iter().map(|nonce| LinkProof { nonce });
        self.proofs = proofs.collect();
        // From here an E1 that takes a record or acknowledgement out of sequence cancels its
        // card's exchange waits, at the unit that faces its neighbour (`mover::ABORT_TILE`),
        // rather than stop unseen.
        for lane in &self.lanes {
            for (card, unit) in [(lane.from, lane.bell), (lane.to, lane.arrived)] {
                let (c, end) = (&mut self.cards[card], lane.end_on(card));
                Mover::set_abort_tile(c.session.device(), &c.window, end, Some(unit))?;
            }
        }
        // The proof's cost, one line a mesh (host clock: staging and posting every send, then
        // polling until every round trip is seen done).
        let ms = |d: &Option<std::time::Duration>| d.unwrap_or_default().as_secs_f64() * 1e3;
        let each = passed.iter().enumerate();
        let each: Vec<_> = each
            .map(|(l, d)| format!("link {l} {:.2} ms", ms(d)))
            .collect();
        eprintln!(
            "mesh: link proof passed in {:.2} ms ({})",
            begun.elapsed().as_secs_f64() * 1e3,
            each.join(", ")
        );
        Ok(())
    }

    /// [`ProofFault::Anomaly`]: a whole record one number past the next
    /// TT-link-written from lane `l`'s sending tile (its E1 idle, the proof not
    /// yet posted) into the receiver's inbox.
    fn forge_record(&mut self, l: usize) -> Result<()> {
        use tt_isa::eth::mover;
        let lane = &self.lanes[l];
        let bad = mover::seq_advance(lane.start_seq(), 2);
        let record = [bad, 16, mover::NO_TILE, 0, 0, 0, 0, bad];
        let bytes: Vec<u8> = record.iter().flat_map(|w| w.to_le_bytes()).collect();
        let tx = lane.end_on(lane.from);
        let c = &mut self.cards[lane.from];
        let d = c.session.device();
        let at = mover::TX_STAGE + 0x1000;
        d.eth_write_fenced(&c.window, tx, at, &bytes)
            .map_err(LinkError::from)?;
        d.eth_tt_link_write(&c.window, tx, at, mover::INBOX, bytes.len())
            .map_err(LinkError::from)?
            .map_err(|_| LinkError::Invalid("the forged record's TT-link write was not latched"))?;
        Ok(())
    }

    /// `, expected E, got G` for a sequence anomaly's code at lane `l`'s end on
    /// `card` (`mover::queue::ANOMALY_PREV` / `ANOMALY_OLD`); empty otherwise.
    fn anomaly_numbers(&mut self, l: usize, card: usize, code: u32) -> String {
        use tt_isa::eth::mover;
        if code != mover::error::RECORD_SEQ && code != mover::error::ACK_SEQ {
            return String::new();
        }
        let end = self.lanes[l].end_on(card);
        let c = &mut self.cards[card];
        let d = c.session.device();
        match Mover::state(d, &c.window, end) {
            Ok(st) => format!(", expected {:#x}, got {:#x}", st.anomaly[0], st.anomaly[1]),
            Err(e) => format!(" (its numbers not read: {e})"),
        }
    }

    /// Link `s`'s proof, numbered `want`, as it stands: its sender's `SENT`, `ACKED`
    /// and error, its receiver's `RECEIVED` and error.
    fn proof_read(&mut self, s: usize, want: u32) -> Result<ProofRead> {
        use tt_isa::eth::mover;
        let lane = &self.lanes[s];
        let (from, to) = (lane.from, lane.to);
        let (tx, rx) = (lane.end_on(from), lane.end_on(to));
        let mut r = ProofRead {
            want,
            ..ProofRead::default()
        };
        {
            let c = &mut self.cards[from];
            let d = c.session.device();
            r.sent = d
                .read32(&c.window, tx.coord(), mover::SENT)
                .map_err(LinkError::from)?;
            r.acked = d
                .read32(&c.window, tx.coord(), mover::ACKED)
                .map_err(LinkError::from)?;
            r.sender_error = d
                .read32(&c.window, tx.coord(), mover::ERROR)
                .map_err(LinkError::from)?;
        }
        let c = &mut self.cards[to];
        let d = c.session.device();
        r.received = d
            .read32(&c.window, rx.coord(), mover::RECEIVED)
            .map_err(LinkError::from)?;
        r.receiver_error = d
            .read32(&c.window, rx.coord(), mover::ERROR)
            .map_err(LinkError::from)?;
        Ok(r)
    }

    /// Link `l`'s end on card `card` as a receiver of TT-link packets: why
    /// what was sent to it did not arrive, in its RX queue's words.
    fn arrival(&mut self, l: usize, card: usize) -> String {
        let end = self.lanes[l].end_on(card);
        let c = &mut self.cards[card];
        let d = c.session.device();
        if d.transport().is_simulated() {
            return "nothing arrived (the simulator does not model TT-link sequence numbers)"
                .into();
        }
        match d.eth_data_queue_seq(&c.window, end) {
            Ok(q) if q.dropped != 0 => format!(
                "packets dropped as duplicates (receiver expects {}, dropped {})",
                q.expects, q.dropped
            ),
            Ok(q) => format!(
                "nothing arrived (receiver expects {}, dropped 0)",
                q.expects
            ),
            Err(e) => format!("nothing arrived (receive state not read: {e})"),
        }
    }

    /// Every Ethernet end's TT-link receive state on the data queue
    /// ([`tt_device::ethernet::TtLinkSeq`]): read on a failure's path only.
    fn ends_seq(&mut self) -> String {
        if self.cards[0].session.device().transport().is_simulated() {
            let mut names = Vec::new();
            for (l, lane) in self.lanes.iter().enumerate() {
                let ends = lane.ends();
                names.extend(ends.map(|c| format!("link {l} card {c} ({})", lane.role(c))));
            }
            return format!(
                "{} not read (ttsim does not model TT-link sequence numbers, divergence row 62)",
                names.join("; ")
            );
        }
        let mut out = Vec::new();
        for (l, lane) in self.lanes.iter().enumerate() {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let role = lane.role(card);
                let c = &mut self.cards[card];
                let q = c
                    .session
                    .device()
                    .eth_data_queue_seq(&c.window, end)
                    .map_or_else(|e| format!("not read ({e})"), |q| q.to_string());
                out.push(format!("link {l} card {card} ({role}): {q}"));
            }
        }
        out.join("; ")
    }

    /// Card `i`'s session.
    pub fn card(&mut self, i: usize) -> &mut Session<T> {
        &mut self.cards[i].session
    }

    /// Wait until lane `l`'s sender has sent everything its card's ops have rung
    /// (its E1 has read every source), so its list may be reloaded and the
    /// sources freed.
    fn settle_sender(&mut self, l: usize) -> Result<()> {
        self.usable()?;
        let lane = &self.lanes[l];
        let end = lane.end_on(lane.from);
        let c = &mut self.cards[lane.from];
        lane.mover.wait_word(
            c.session.device(),
            &c.window,
            end,
            end.coord(),
            tt_isa::eth::mover::queue::ISSUED,
            lane.rung,
        )?;
        self.lanes[l].in_flight.clear();
        Ok(())
    }

    /// Refused once the senders stopped at a failed streamed replay
    /// ([`MeshError::Stopped`]).
    pub fn usable(&self) -> Result<()> {
        match &self.stopped {
            Some(why) => Err(MeshError::Stopped { why: why.clone() }),
            None => Ok(()),
        }
    }

    /// Wait until every sender has sent everything rung so far: then the mesh holds no tensor of
    /// an exchange any more. ([`Session::sync`] on a card
    /// waits for its ops, which wait for what it receives, not for what it
    /// sent.)
    pub fn settle(&mut self) -> Result<()> {
        (0..self.lanes.len()).try_for_each(|l| self.settle_sender(l))
    }

    /// Tensors copied from cards to their neighbours, all in one exchange: each [`Move`]'s `sent`
    /// into its `into`, no two moves between the same cards the same way. Device-driven and
    /// asynchronous: the ops that follow on each card run after the data is there. A lane's tensors
    /// go in as few vectored transfers as fit, and each card runs one op for the lot, so the
    /// exchange's fixed cost is paid once, not once a tensor (the data-parallel lane's gradient
    /// exchanges). The mesh holds the tensors until they are across ([`Mesh::settle`], or a later
    /// exchange on their lane, which settles first): a caller may drop its own at once, but not
    /// write to a sent one before that. No op but the exchange's own runs on any card.
    pub fn move_into(&mut self, moves: &[Move]) -> Result<()> {
        let mut lists: Vec<Vec<Entry>> = vec![Vec::new(); self.lanes.len()];
        let mut bytes = vec![0; self.lanes.len()];
        let mut tensors = vec![Vec::new(); self.lanes.len()];
        for (i, m) in moves.iter().enumerate() {
            let (from, to) = (m.from, m.to);
            if let Some(c) = &self.capture {
                if !(c.cards.contains(&from) && c.cards.contains(&to)) {
                    return Err(MeshError::Refused(format!(
                        "a move from card {from} to card {to} in a capture of cards {:?}",
                        c.cards
                    )));
                }
            }
            let l = self.lane(from, to).ok_or_else(|| {
                MeshError::Refused(format!(
                    "card {from} has no link to card {to}: a tensor goes from a card to its \
                     neighbours"
                ))
            })?;
            if moves[..i].iter().any(|o| (o.from, o.to) == (from, to)) {
                return Err(MeshError::Refused(format!(
                    "two moves from card {from} to card {to} in one exchange: name every tensor in \
                     one"
                )));
            }
            if m.sent.len() != m.into.len() {
                return Err(MeshError::Refused(format!(
                    "card {to} has {} destinations for card {from}'s {} tensors",
                    m.into.len(),
                    m.sent.len()
                )));
            }
            for (i, (t, o)) in m.sent.iter().zip(m.into).enumerate() {
                if (t.rows, t.cols, t.elem) != (o.rows, o.cols, o.elem) {
                    return Err(MeshError::Refused(format!(
                        "card {to}'s destination {i} is [{}, {}] {:?}, card {from} sends [{}, {}] \
                         {:?}",
                        o.rows, o.cols, o.elem, t.rows, t.cols, t.elem
                    )));
                }
            }
            let pairs: Vec<_> = m.sent.iter().copied().zip(m.into.iter().copied()).collect();
            lists[l] = transfers_many(&pairs, self.lanes[l].arrived, self.max_transfer(), from);
            bytes[l] = slot_bytes(m.sent.iter().copied());
            if self.capture.is_none() {
                tensors[l] = m.sent.iter().chain(m.into).map(|&t| t.clone()).collect();
            }
        }
        for m in moves {
            for o in m.into {
                (self.cards[m.to].session.drop_twin(o)).map_err(on(m.to))?;
            }
        }
        let descs = (0..self.len()).map(|c| {
            let sent = moves.iter().filter(|m| m.from == c).flat_map(|m| m.sent);
            let into = moves.iter().filter(|m| m.to == c).flat_map(|m| m.into);
            // It reads what its card sends and writes what its card receives, through the E1s,
            // not its own movers.
            OpDesc::new("mesh exchange", sent.copied(), into.copied()).moved_by("E1")
        });
        self.run_exchange(&lists, tensors, descs.collect())?;
        for (n, c) in self.cards.iter_mut().enumerate() {
            let sends = moves.iter().filter(|m| m.from == n).map(|m| {
                // Where each sends the other something, the exchange's end says where both are.
                // Folded exchanges are one op at the fold's end: none says yet where the other
                // card is.
                let back = moves
                    .iter()
                    .any(|o| (o.from, o.to) == (m.to, n) && !o.sent.is_empty());
                let both = self.fold.is_none() && back && !m.sent.is_empty();
                (c.side(m.to), m.sent, both)
            });
            let sends: Vec<_> = sends.collect();
            c.session.note_exchange(&sends).map_err(on(n))?;
        }
        for (t, o) in moves.iter().flat_map(|m| m.sent.iter().zip(m.into)) {
            o.set_pad(t.pad());
        }
        self.captured(lists, bytes);
        Ok(())
    }

    /// [`Mesh::move_into`] into new tensors: for each `(from, to, sent)`, the tensors made on card
    /// `to`, in order. Allocating them is an op on that card.
    pub fn moved(
        &mut self,
        moves: &[(usize, usize, &[&DramTensor])],
    ) -> Result<Vec<Vec<DramTensor>>> {
        let mut out: Vec<Vec<DramTensor>> = Vec::with_capacity(moves.len());
        for &(from, to, sent) in moves {
            let Some(side) = self.lane(from, to).map(|_| self.cards[to].side(from)) else {
                // `move_into`'s to refuse.
                out.push(sent.iter().map(|&t| t.clone()).collect());
                continue;
            };
            let session = &mut self.cards[to].session;
            let landing =
                |t: &&DramTensor| (session.landing(side, t.rows, t.cols, t.elem)).map_err(on(to));
            out.push(sent.iter().map(landing).collect::<Result<_>>()?);
        }
        let into: Vec<Vec<&DramTensor>> = out.iter().map(|os| os.iter().collect()).collect();
        let each = moves.iter().zip(&into);
        let each = each.map(|(&(from, to, sent), into)| Move {
            from,
            to,
            sent,
            into,
        });
        self.move_into(&each.collect::<Vec<_>>())?;
        Ok(out)
    }

    /// Every card of `group`'s tensors on every card of it: `parts[i]` are card `group[i]`'s, and
    /// `[i][j]` of what is returned, on card `group[i]`, card `group[j]`'s, in order; nothing where
    /// `i == j` (the caller's own). Shapes may differ from card to card.
    ///
    /// `group` lists cards in order, each a neighbour of the one before. Parts travel both ways at
    /// once, each card passing on what the last exchange brought it: `len / 2` exchanges where the
    /// group is a whole ring, `len - 1` along a line (part of a ring, or a pair: one).
    ///
    /// The mesh holds every tensor until it is across, as [`Mesh::move_into`] says.
    pub fn all_gather(
        &mut self,
        group: &[usize],
        parts: &[&[&DramTensor]],
    ) -> Result<Vec<Vec<Vec<DramTensor>>>> {
        let k = group.len();
        if parts.len() != k {
            return Err(MeshError::Refused(format!(
                "parts of {} cards for a group of {k}",
                parts.len()
            )));
        }
        for (i, c) in group.iter().enumerate() {
            let apart = i > 0 && self.lane(group[i - 1], *c).is_none();
            if apart || *c >= self.len() || group[..i].contains(c) {
                return Err(MeshError::Refused(format!(
                    "a group is cards in order, each once and each a neighbour of the one before, \
                     of this mesh's {}: got {group:?}",
                    self.len()
                )));
            }
        }
        let mut out: Vec<Vec<Vec<DramTensor>>> = Vec::new();
        out.resize_with(k, || (0..k).map(|_| Vec::new()).collect());
        for hops in ring::gather_steps(k, k > 2 && k == self.len()) {
            let sent: Vec<Vec<&DramTensor>> = (hops.iter())
                .map(|h| match h.part == h.from {
                    true => parts[h.part].to_vec(),
                    false => out[h.from][h.part].iter().collect(),
                })
                .collect();
            let moves: Vec<_> = (hops.iter().zip(&sent))
                .map(|(h, sent)| (group[h.from], group[h.to], sent.as_slice()))
                .collect();
            let got = self.moved(&moves)?;
            for (h, ts) in hops.iter().zip(got) {
                out[h.to][h.part] = ts;
            }
        }
        Ok(out)
    }

    /// Refused unless this mesh is a pair.
    fn a_pair(&self) -> Result<()> {
        match self.len() {
            2 => Ok(()),
            n => Err(MeshError::Refused(format!(
                "an exchange of a pair, on a mesh of {n} cards"
            ))),
        }
    }

    /// On a pair, each card's `sent[c]` into a new tensor of its shape on the other card:
    /// returns `[on card 0 (card 1's), on card 1 (card 0's)]` ([`Mesh::moved`]).
    /// [`Mesh::exchange_into`] writes into existing ones.
    pub fn exchange(&mut self, sent: [&DramTensor; 2]) -> Result<[DramTensor; 2]> {
        let got = self.exchange_many([&[sent[0]], &[sent[1]]])?;
        Ok(got.map(|ts| ts.into_iter().next().expect("one sent")))
    }

    /// [`Mesh::exchange`] into existing tensors: `into[r]`, on card `r`, takes
    /// the other card's `sent[1 - r]`, which must have its shape and element.
    pub fn exchange_into(&mut self, sent: [&DramTensor; 2], into: [&DramTensor; 2]) -> Result<()> {
        self.exchange_many_into([&[sent[0]], &[sent[1]]], [&[into[0]], &[into[1]]])
    }

    /// Several tensors each way in one exchange of a pair: card `c`'s `sent[c]` (any
    /// number, any shapes) into new tensors on the other card, returned in
    /// order, `[on card 0 (card 1's), on card 1 (card 0's)]`.
    pub fn exchange_many(&mut self, sent: [&[&DramTensor]; 2]) -> Result<[Vec<DramTensor>; 2]> {
        self.a_pair()?;
        let got = self.moved(&[(1, 0, sent[1]), (0, 1, sent[0])])?;
        Ok(pair(got))
    }

    /// [`Mesh::exchange_many`] into existing tensors: `into[r][i]`, on card
    /// `r`, takes the other card's `sent[1 - r][i]`, of its shape and element.
    pub fn exchange_many_into(
        &mut self,
        sent: [&[&DramTensor]; 2],
        into: [&[&DramTensor]; 2],
    ) -> Result<()> {
        self.a_pair()?;
        let way = |from: usize, to: usize| Move {
            from,
            to,
            sent: sent[from],
            into: into[to],
        };
        self.move_into(&[way(1, 0), way(0, 1)])
    }

    /// An exchange's transfers kept by an open capture, with its record ([`meter`]).
    fn captured(&mut self, lists: Vec<Vec<Entry>>, tensor_bytes: Vec<u64>) {
        let label = self.cards[0].session.op_label();
        if let Some(c) = self.capture.as_mut() {
            c.exchanges
                .push(ExchangeRecord::of(label, &lists, tensor_bytes));
            for (to, from) in c.lists.iter_mut().zip(lists) {
                to.extend(from);
            }
        }
    }

    /// Card `c`'s entries for one exchange, a neighbour each: ring its sender by what its lane
    /// takes in `lists`, wait for what comes back.
    fn entries_of(&self, c: usize, lists: &[Vec<Entry>]) -> Vec<Vec<[u32; 8]>> {
        let card = &self.cards[c];
        let len = |from, to| {
            let lane = self
                .lane(from, to)
                .expect("neighbours have a lane each way");
            lists[lane].len() as u32
        };
        let sides = card.peers.iter().zip(&card.words);
        sides
            .map(|(&p, &words)| exchange_entries(words, len(c, p), len(p, c)))
            .collect()
    }

    /// Load each sender's list (once it is idle) and enqueue each card's
    /// ring-and-wait op for `lists` (lane `l`'s sends in `lists[l]`), card
    /// `c`'s op described by `descs[c]`.
    /// `tensors[l]` is what lane `l`'s sends read and write.
    fn run_exchange(
        &mut self,
        lists: &[Vec<Entry>],
        tensors: Vec<Vec<DramTensor>>,
        descs: Vec<OpDesc>,
    ) -> Result<()> {
        self.usable()?;
        let entries: Vec<_> = (0..self.len()).map(|c| self.entries_of(c, lists)).collect();
        // A planned capture whose plan stopped queues no op more (`Session::plan_stopped`), and
        // its end refuses it: its card would never ring, its neighbours' transfers would wait
        // out their deadline, and their ops would wait for arrivals that never come. So
        // no card exchanges, nothing loaded and nothing rung, where any card's plan has
        // stopped or would stop at this exchange's op (asked before anything is loaded).
        if self.fold.is_none() {
            let mut takes = true;
            for (card, entries) in self.cards.iter_mut().zip(&entries) {
                let jobs = signal_jobs("mesh exchange", entries.clone());
                if !jobs.is_empty() {
                    takes &= card.session.plan_takes_signal(&jobs);
                }
            }
            if !takes
                || self
                    .cards
                    .iter()
                    .any(|c| c.session.plan_stopped().is_some())
            {
                return Ok(());
            }
        }
        if let Some(c) = self.capture.as_ref() {
            // A trace's list that the region does not hold whole is streamed at its replay
            // ([`Mesh::replay`]); only an entry no ring holds is refused, and the probe's room.
            let most = RingShape::with_slots(2).map_or(0, |r| r.pieces);
            for ((held, new), lane) in c.lists.iter().zip(lists).zip(&self.lanes) {
                let s = lane.from;
                if let Some(n) = new.iter().map(|e| list_size(std::iter::once(e)).1).max() {
                    if n > most {
                        return Err(MeshError::Refused(format!(
                            "card {s}'s exchange has a transfer of {n} pieces, more than a \
                             streamed sender list's ring holds ({most})"
                        )));
                    }
                }
                let (entries, pieces) = list_size(held.iter().chain(new));
                let probe = PROBE_LIST_PIECES.load(std::sync::atomic::Ordering::Relaxed);
                if pieces > probe {
                    return Err(MeshError::Refused(format!(
                        "a mesh trace's exchanges outgrow one loaded list (the probe's {probe} \
                         pieces): card {s}'s sender would hold {entries} entries and {pieces} \
                         pieces at the capture's exchange {}",
                        c.exchanges.len() + 1,
                    )));
                }
            }
        }
        if let Some(f) = self.fold.as_mut() {
            for (to, list) in f.lists.iter_mut().zip(lists) {
                to.extend_from_slice(list);
            }
            for (to, new) in f.tensors.iter_mut().zip(tensors) {
                to.extend(new);
            }
            for (c, (desc, new)) in descs.into_iter().zip(entries).enumerate() {
                for (to, new) in f.entries[c].iter_mut().zip(new) {
                    to.extend(new);
                }
                f.descs[c] = Some(match f.descs[c].take() {
                    Some(d) => d.join(desc),
                    None => desc,
                });
            }
            return Ok(());
        }
        for (l, list) in lists.iter().enumerate() {
            if !list.is_empty() {
                self.load(l, list)?;
            }
        }
        self.hold(tensors);
        let mut parts: Vec<_> = descs.into_iter().zip(entries).map(Some).collect();
        self.on_every(|m, c| {
            let (desc, entries) = parts[c].take().expect("each card's op once");
            m.ring_and_wait(c, "mesh exchange", entries, lists, desc)
        })
    }

    /// Each lane's `tensors`, which the ops about to be queued send, held until its sender is idle.
    fn hold(&mut self, tensors: Vec<Vec<DramTensor>>) {
        for (lane, new) in self.lanes.iter_mut().zip(tensors) {
            lane.in_flight.extend(new);
        }
    }

    /// Run `f` for each card in turn, with any sync a card's session
    /// would make at once (the profile mode, batching off) held until all
    /// have issued: each card's part of an exchange waits for its
    /// neighbours' data, so a card that synced before they issued would wait
    /// out its deadline (`Session::defer_sync`).
    fn on_every(&mut self, mut f: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<()> {
        for c in &mut self.cards {
            c.session.defer_sync(true);
        }
        let mut issued = Ok(());
        self.last_issue.fill(None);
        for c in 0..self.len() {
            issued = f(self, c);
            self.last_issue[c] = Some((std::time::Instant::now(), issued.is_ok()));
            if issued.is_err() {
                break;
            }
        }
        let mut finished = Ok(());
        for (i, c) in self.cards.iter_mut().enumerate() {
            c.session.defer_sync(false);
            if let Err(e) = c.session.finish_deferred() {
                if finished.is_ok() {
                    finished = Err(MeshError::Tensor { card: i, error: e });
                }
            }
        }
        issued.and(finished)
    }

    /// Every card's side of the exchanges, for a failure's report: read on the failure path only.
    /// For each card and neighbour, that unit's last list queued and finished
    /// ([`Session::probe_unit_queue`]) and its [`BELL`] and [`ARRIVED`] words (the doorbell the
    /// card's ops ring for its sender, and the credits the neighbour's sender has given it), the
    /// count its ops rang, and its sender's `ISSUED` and error words; and whether the last [`Mesh::on_every`] issued each card's half,
    /// and the host time from the first to the last. What tells a card that lags, a half never issued and a
    /// credit sent but lost apart.
    pub fn diagnose(&mut self) -> String {
        // Each piece printed as it is read, host facts first and each card read announced before it
        // is made, so a report cut short (a read the bus refuses) still names how far it got.
        let mut out = Vec::new();
        let mut say = |line: String| {
            eprintln!("mesh diagnosis: {line}");
            out.push(line);
        };
        let issued: Vec<_> = self.last_issue.iter().map_while(|i| *i).collect();
        let how = |ok: bool| if ok { "ok" } else { "FAILED" };
        let halves = issued.iter().enumerate().map(|(c, i)| match c {
            0 => format!("card 0's half {}", how(i.1)),
            c => format!("card {c}'s {}", how(i.1)),
        });
        let halves = halves.collect::<Vec<_>>().join(", ");
        say(match (issued.first(), issued.last()) {
            (Some(first), Some(last)) if issued.len() == self.len() => format!(
                "the last exchange issued {halves}, {:.3} ms apart",
                last.0.duration_since(first.0).as_secs_f64() * 1e3
            ),
            (Some(_), _) => format!(
                "the last exchange issued {halves} and NOT card {}'s",
                issued.len()
            ),
            _ => "no exchange issued since the mesh opened".to_string(),
        });
        for (s, c) in self.cards.iter().enumerate() {
            for (u, &peer) in c.peers.iter().enumerate() {
                let queued = c.session.probe_queued(u);
                let names: Vec<String> = queued
                    .iter()
                    .take(20)
                    .map(|(n, w)| format!("{n} {w}"))
                    .collect();
                let lane = self.lane(s, peer).expect("neighbours have a lane each way");
                say(format!(
                    "card {s} (host's record): its ops rang {:#x} for card {peer}; unit {u}'s \
                     queued lists [{}]{}",
                    self.lanes[lane].rung,
                    names.join(", "),
                    if queued.len() > 20 { " ..." } else { "" }
                ));
            }
            let units = c.session.probe_unfinished();
            say(format!(
                "card {s} (host's record): {} units with lists not seen finished: {}",
                units.len(),
                units.join("; ")
            ));
        }
        for s in 0..self.len() {
            let sends = self.lanes.iter().filter(|l| l.from == s);
            let senders: Vec<_> = sends.map(|l| (l.to, l.end_on(s))).collect();
            let Card {
                session,
                window,
                words,
                ..
            } = &mut self.cards[s];
            if s > 0 {
                say(format!(
                    "reading card {s}'s ARC telemetry (is card {s} on the bus?)"
                ));
                let alive = session
                    .device()
                    .chip_telemetry(window)
                    .map_or_else(|e| format!("refused: {e}"), |_| "read".to_string());
                say(format!("card {s}'s ARC telemetry: {alive}"));
            }
            for (u, words) in words.iter().enumerate() {
                say(format!("reading card {s}'s unit {u} queue"));
                let queue = session.probe_unit_queue(u);
                say(format!(
                    "card {s}'s unit {u} lists queued/finished {}",
                    queue.map_or("(mover not running)".to_string(), |(q, f)| format!(
                        "{q:#x}/{f:#x}"
                    ))
                ));
                say(format!(
                    "reading card {s}'s unit {u} credit words BELL and ARRIVED"
                ));
                let d = session.device();
                let bell = word(d, window, *words, tt_isa::dm::credit_word(BELL) as u64);
                let arrived = word(d, window, *words, tt_isa::dm::credit_word(ARRIVED) as u64);
                say(format!(
                    "card {s}'s unit {u} BELL {bell}, ARRIVED {arrived}"
                ));
            }
            // The senders' own queue words in E1's L1, read as `settle_sender` reads them: reads
            // only, nothing of E0 or the firmware's own L1 is touched.
            for (to, end) in senders {
                say(format!(
                    "reading card {s}'s sender (E1) to card {to}, ISSUED and error words"
                ));
                let d = session.device();
                let issued = word(d, window, end.coord(), tt_isa::eth::mover::queue::ISSUED);
                let error = word(d, window, end.coord(), tt_isa::eth::mover::ERROR);
                say(format!(
                    "card {s}'s sender to card {to} ISSUED {issued}, error {error}"
                ));
            }
        }
        // Every Ethernet end: its mover's words and its TT-link receive state, reads only.
        for (l, lane) in self.lanes.iter().enumerate() {
            for card in lane.ends() {
                let tile = lane.end_on(card);
                let role = lane.role(card);
                let (x, y) = (tile.coord().x(), tile.coord().y());
                let Card {
                    session, window, ..
                } = &mut self.cards[card];
                let d = session.device();
                say(format!(
                    "reading link {l}'s {role} on card {card} (E1 at ({x}, {y}))"
                ));
                let state = Mover::state(d, window, tile)
                    .map_or_else(|e| format!("refused: {e}"), |st| format!("{st:?}"));
                let seq = d
                    .eth_data_queue_seq(window, tile)
                    .map_or_else(|e| format!("not read ({e})"), |q| q.to_string());
                say(format!(
                    "link {l}'s {role} on card {card}: TT-link {seq}; mover {state}"
                ));
            }
        }
        out.join("; ")
    }

    fn load(&mut self, l: usize, list: &[Entry]) -> Result<()> {
        self.lanes[l].loaded = None;
        self.settle_sender(l)?;
        let lane = &mut self.lanes[l];
        let (dir, bell) = (lane.dir(), lane.doorbell());
        let c = &mut self.cards[lane.from];
        let issued =
            (lane.mover).load_entries(c.session.device(), &c.window, dir, bell, list, 0)?;
        if issued != lane.rung {
            return Err(MeshError::Refused(format!(
                "card {}'s sender has sent {issued} transfers, its ops rang {}",
                lane.from, lane.rung
            )));
        }
        Ok(())
    }

    /// Card `c`'s op, `entries` a neighbour ([`Mesh::entries_of`]): ring its senders by what
    /// `lists` holds of their lanes, wait for the neighbours' arrivals and
    /// take them back off the count; `desc` names the tensors exchanged.
    fn ring_and_wait(
        &mut self,
        c: usize,
        what: &'static str,
        entries: Vec<Vec<[u32; 8]>>,
        lists: &[Vec<Entry>],
        desc: OpDesc,
    ) -> Result<()> {
        let jobs = signal_jobs(what, entries);
        if jobs.is_empty() {
            return Ok(());
        }
        signal_op(&mut self.cards[c].session, jobs, desc).map_err(on(c))?;
        for (lane, list) in self.lanes.iter_mut().zip(lists) {
            if lane.from == c {
                lane.rung = lane.rung.wrapping_add(list.len() as u32);
            }
        }
        Ok(())
    }

    /// Fold the exchanges until [`Mesh::fold_end`] into one op a card
    /// (`docs/guide/multi-card.md`): each exchange's
    /// transfers and entries are kept, in order, and `fold_end` loads each
    /// sender's list once and submits one list a card with every exchange's
    /// entries -- no op and no barrier an exchange. Exchange `i + 1`'s ring
    /// follows exchange `i`'s wait on each card, so a chain keeps its order;
    /// only the neighbours' units wait, so the ops between folded exchanges must not be
    /// enqueued meanwhile (a probe of the exchange path's floor, not an API).
    #[doc(hidden)]
    pub fn fold_begin(&mut self) -> Result<()> {
        if self.fold.is_some() {
            return Err(MeshError::Refused("already folding".into()));
        }
        self.fold = Some(Fold {
            lists: vec![Vec::new(); self.lanes.len()],
            tensors: vec![Vec::new(); self.lanes.len()],
            entries: (self.cards.iter())
                .map(|c| vec![Vec::new(); c.peers.len()])
                .collect(),
            descs: vec![None; self.len()],
        });
        Ok(())
    }

    /// See [`Mesh::fold_begin`].
    #[doc(hidden)]
    pub fn fold_end(&mut self) -> Result<()> {
        let f = self
            .fold
            .take()
            .ok_or_else(|| MeshError::Refused("not folding".into()))?;
        for (l, list) in f.lists.iter().enumerate() {
            if !list.is_empty() {
                self.load(l, list)?;
            }
        }
        self.hold(f.tensors);
        let (what, lists) = ("mesh exchanges, folded", f.lists);
        let mut parts: Vec<_> = f.descs.into_iter().zip(f.entries).map(Some).collect();
        self.on_every(|m, c| {
            let (desc, entries) = parts[c].take().expect("each card's op once");
            let desc = desc.unwrap_or_else(|| OpDesc::new(what, [], []).moved_by("E1"));
            m.ring_and_wait(c, what, entries, &lists, desc)
        })
    }

    /// Open a capture on every card: the ops and exchanges until
    /// [`Mesh::end_trace`] run now and are recorded.
    pub fn begin_trace(&mut self) -> Result<()> {
        let all: Vec<usize> = (0..self.len()).collect();
        self.begin_trace_as(&all, Begin::Plain).map(|_| ())
    }

    /// Open a capture on `cards` as `begin` says, one of them without a plan to apply capturing
    /// plainly. `false`, beginning nothing, where none has one. The mesh's other cards run on; an
    /// exchange that is not between `cards` is refused until [`Mesh::end_trace`].
    pub fn begin_trace_as(&mut self, cards: &[usize], begin: Begin) -> Result<bool> {
        let named = |(i, c): (usize, &usize)| *c < self.len() && !cards[..i].contains(c);
        if cards.is_empty() || !cards.iter().enumerate().all(named) {
            return Err(MeshError::Refused(format!(
                "a capture of cards {cards:?} of {}",
                self.len()
            )));
        }
        match begin {
            Begin::Plain => self.begin_each(cards, |s| s.begin_trace().map(|()| true)),
            Begin::Planning => self.begin_each(cards, |s| s.begin_trace_planning().map(|()| true)),
            Begin::Planned(_) if !self.has_pending_plan(cards) => Ok(false),
            Begin::Planned(key) => self.begin_each(cards, |s| s.begin_trace_planned_as(key)),
            Begin::Cached(key) if !self.has_plan(cards, key) => Ok(false),
            Begin::Cached(key) => self.begin_each(cards, |s| s.begin_trace_cached(key)),
        }
    }

    /// Whether the last plan pass of any of `cards` made a plan ([`Session::has_pending_plan`]).
    pub fn has_pending_plan(&self, cards: &[usize]) -> bool {
        let mut cards = cards.iter().map(|&c| &self.cards[c]);
        cards.any(|c| c.session.has_pending_plan())
    }

    /// [`Session::keep_plan_as`] on each of `cards`, each its own part's plan.
    pub fn keep_plan_as(&mut self, cards: &[usize], key: u64, name: &str) {
        for &c in cards {
            let session = &mut self.cards[c].session;
            session.keep_plan_as(key, &format!("{name}, card {c}"));
        }
    }

    /// Whether [`Begin::Cached`] would apply a plan on `cards`: one keeps it under `key`, and each
    /// that does not is known to plan nothing. One card's file of an earlier process lost, the
    /// others' are not used either: all plan again.
    pub fn has_plan(&mut self, cards: &[usize], key: u64) -> bool {
        // Every card asked: each reads its own.
        let has: Vec<(bool, bool)> = (cards.iter())
            .map(|&c| {
                let session = &mut self.cards[c].session;
                (session.has_plan(key), session.plans_nothing(key))
            })
            .collect();
        let lost = has.iter().any(|&(has, nothing)| !has && !nothing);
        if lost {
            for &c in cards {
                self.cards[c].session.drop_plan(key);
            }
        }
        !lost && has.iter().any(|h| h.0)
    }

    /// Open a capture on each of `cards` by `begin` (`true`: begun), or plainly where it begins
    /// nothing; `true` if any card's `begin` began. A card that fails ends what the others began.
    fn begin_each(
        &mut self,
        cards: &[usize],
        begin: impl Fn(&mut Session<T>) -> std::result::Result<bool, TensorError>,
    ) -> Result<bool> {
        if self.capture.is_some() {
            return Err(MeshError::Refused("a mesh capture is open".into()));
        }
        let mut any = false;
        for (i, &c) in cards.iter().enumerate() {
            let session = &mut self.cards[c].session;
            let begun = begin(session).and_then(|b| match b {
                true => Ok(true),
                false => session.begin_trace().map(|()| false),
            });
            match begun {
                Ok(b) => any |= b,
                Err(e) => {
                    for &c in &cards[..i] {
                        let session = &mut self.cards[c].session;
                        if let Ok(t) = session.end_trace() {
                            let _ = session.release_trace(t);
                        }
                    }
                    return Err(on(c)(e));
                }
            }
        }
        self.capture = Some(Captured::of(cards, self.lanes.len()));
        Ok(any)
    }
}

impl<T: Transport> Mesh<T>
where
    Session<T>: Send,
{
    /// Close the capture: each card's end of trace (its barrier analysis, pruning and store) on
    /// its own thread at once ([`Mesh::each_card`]), as a replay is issued. Each touches only its
    /// card's session; the cards' parts are the same size, so one after the other most of the time
    /// was serial for nothing (two-card Qwen4: ~98 s of a 389-s build). A
    /// card that fails gives back the others' traces.
    pub fn end_trace(&mut self) -> Result<MeshTrace> {
        let captured = self
            .capture
            .take()
            .ok_or_else(|| MeshError::Refused("no mesh capture is open".into()))?;
        let cards = &captured.cards;
        let ended = self.each_card(|c, s| cards.contains(&c).then(|| s.end_trace()));
        let mut ended: Vec<_> = ended.into_iter().map(Some).collect();
        let mut traces = Vec::with_capacity(cards.len());
        let mut failed = None;
        for &c in cards {
            match ended[c].take().flatten().expect("each card once") {
                Ok(t) => traces.push((c, t)),
                Err(e) => {
                    failed.get_or_insert(on(c)(e));
                }
            }
        }
        if let Some(e) = failed {
            for (c, t) in traces {
                let _ = self.cards[c].session.release_trace(t);
            }
            return Err(e);
        }
        let traces = traces.into_iter().map(|(_, t)| t).collect();
        let id = self.next_trace;
        self.next_trace += 1;
        // What each sender's loaded list holds against what its descriptors fit, in the startup
        // report: which trace a larger shape would push past `queue::fits`.
        let sizes = captured.lists.iter().zip(&self.lanes).map(|(l, lane)| {
            let size = list_size(l.iter());
            format!(
                "card {}'s sender {} entries, {} pieces ({} B)",
                lane.from,
                size.0,
                size.1,
                list_bytes(size)
            )
        });
        let sizes: Vec<_> = sizes.collect();
        crate::startup::note(
            "mesh trace exchanges",
            std::time::Duration::ZERO,
            format!(
                "mesh trace {id}: {} exchanges; {}, of {} B (a list past it is streamed)",
                captured.exchanges.len(),
                sizes.join(", "),
                tt_isa::eth::mover::queue::DESCRIPTORS_END - tt_isa::eth::mover::queue::LIST,
            ),
        );
        Ok(MeshTrace {
            traces,
            captured,
            id,
        })
    }

    /// Run a mesh trace again: every card's trace replayed, each sender's list
    /// holding the capture's transfers. The replayed ops ring and wait for
    /// the same counts the capture's did.
    ///
    /// **A sender's list is loaded once a trace, not once a replay.** It is
    /// loaded (once its sender is idle) only when it holds something else: a
    /// list holding exactly one replay's transfers, loaded with its first
    /// entry at the sender's next transfer (`queue::BASE`), lines up with
    /// every later replay of the same trace, each of which sends all of it.
    /// Rewriting it every replay cost the host ~95 ns a word over the BAR
    /// before either card started (run `1795968174`: ~24 us of a 39.3-us
    /// exchange at `[1, 512]`, ~0.76 ms of MNIST's data-parallel step).
    /// The sender is still settled first (its last replay's sources read).
    ///
    /// **A list the region does not hold whole is streamed** (`link::QueueStream`;
    /// `tt_isa::eth::mover::queue::fits`): a long prefill chunk's exchanges (two-card
    /// Inkling at 512 rows, ~90 KB of entries and pieces against 64 KiB). Its first window is
    /// written before the cards start; while they run, the host reads each sender's
    /// `ISSUED`, rewrites the slots and pieces E1 has sent with the next entries, fences them
    /// and advances `LIMIT` (the hazard rule is `link::stream`'s). This replay then returns
    /// only once every entry is written, the host polling meanwhile. A refill that fails, or
    /// a stall ([`STREAM_STALL`]), fails the replay ([`MeshError::Stream`]) and cancels every
    /// card's exchange waits ([`STREAM_ABORT`]). [`Mesh::stream_stats`] says how near each E1
    /// came to its bound.
    ///
    /// **Every card's replay is issued at once** ([`Mesh::each_card`]): a
    /// replay's start is a few uncached writes a unit (~1.8 us; 120 units a
    /// card), so issued one card after the other, card 1 started ~0.22 ms
    /// after card 0 and every exchange waited for it (the data-parallel
    /// lane's meter, MNIST's 0.435-ms replay issue).
    pub fn replay(&mut self, t: &MeshTrace) -> Result<()> {
        self.replay_all(&[t])
    }

    /// [`Mesh::replay`] of several traces at once, no two of them of the same card.
    pub fn replay_all(&mut self, ts: &[&MeshTrace]) -> Result<()> {
        self.usable()?;
        let of: Vec<usize> = ts.iter().flat_map(|t| t.cards()).copied().collect();
        if (1..of.len()).any(|i| of[..i].contains(&of[i])) {
            return Err(MeshError::Refused(format!(
                "traces of cards {of:?} replayed at once: each card once"
            )));
        }
        // A lane's list is the trace's that has its ends: of the cards' own traces, one at most.
        let lists: Vec<Option<(u64, &[Entry])>> = (0..self.lanes.len())
            .map(|l| {
                let mut lists = ts.iter().map(|t| (t.id, &t.captured.lists[l][..]));
                lists.find(|(_, list)| !list.is_empty())
            })
            .collect();
        let mut streams: Vec<Option<QueueStream>> = self.lanes.iter().map(|_| None).collect();
        for s in 0..self.lanes.len() {
            let Some((id, list)) = lists[s] else {
                continue;
            };
            let (entries, pieces) = list_size(list.iter());
            let probe = PROBE_STREAM_SLOTS.load(std::sync::atomic::Ordering::Relaxed);
            if probe == 0 && tt_isa::eth::mover::queue::fits(entries, pieces) {
                if self.lanes[s].loaded == Some(id) {
                    self.settle_sender(s)?;
                } else {
                    self.load(s, list)?;
                    self.lanes[s].loaded = Some(id);
                }
            } else {
                streams[s] = Some(self.stream_start(s, list, probe)?);
            }
        }
        for c in &mut self.cards {
            c.session.defer_sync(true);
        }
        let part = |c: usize| ts.iter().find_map(|t| t.on(c));
        let issued = self.each_card(|c, s| part(c).map_or(Ok(()), |t| s.replay(t)));
        // Refilled while the cards run, before any sync a card's session deferred: a sync
        // would wait for exchanges whose transfers are not yet written.
        let all_issued = issued.iter().all(|r| r.is_ok());
        let streamed = match all_issued {
            true => self.stream(&mut streams),
            false => Err(MeshError::Refused(
                "a card's replay was not issued: its streamed sender list stopped".into(),
            )),
        };
        let streamed = match streamed {
            Err(e) if streams.iter().any(Option::is_some) => {
                self.abort_exchanges();
                self.stopped = Some(e.to_string());
                Err(e)
            }
            _ => Ok(()),
        };
        for (s, st) in streams.iter().enumerate() {
            if let Some(st) = st {
                self.lanes[s].streamed = Some(st.stats());
            }
        }
        let mut first = Ok(());
        for (c, (card, r)) in self.cards.iter_mut().zip(issued).enumerate() {
            card.session.defer_sync(false);
            let finished = card.session.finish_deferred();
            if first.is_ok() {
                first = r.and(finished).map_err(on(c));
            }
        }
        for (lane, list) in self.lanes.iter_mut().zip(&lists) {
            let sent = list.map_or(0, |(_, list)| list.len() as u32);
            lane.rung = lane.rung.wrapping_add(sent);
        }
        // A card whose replay was not issued says why; otherwise a failed stream does.
        match all_issued {
            true => streamed.and(first),
            false => first.and(streamed),
        }
    }

    /// What each lane's stream saw in the last replay that streamed its list: how near E1
    /// came to its bound (`min_ahead`) and how long it waited there (`stalled`). `None` for a
    /// sender whose lists were all loaded whole.
    pub fn stream_stats(&self) -> Vec<Option<StreamStats>> {
        self.lanes.iter().map(|l| l.streamed).collect()
    }

    /// Start streaming lane `s`'s sends through its sender's ring (`link::QueueStream`): the
    /// sender settled, every entry checked, the first window written. `probe`: a ring of that
    /// many slots ([`probe_stream`]), 0 the list's own ([`RingShape::for_list`]).
    fn stream_start(&mut self, s: usize, list: &[Entry], probe: u32) -> Result<QueueStream> {
        self.lanes[s].loaded = None;
        self.settle_sender(s)?;
        let lane = &mut self.lanes[s];
        let (from, dir, bell) = (lane.from, lane.dir(), lane.doorbell());
        let (c, m) = (&mut self.cards[from], &mut lane.mover);
        let encoded = m.encode(list)?;
        let ring = match probe {
            0 => RingShape::for_list(&encoded),
            n => RingShape::with_slots(n),
        }
        .ok_or_else(|| {
            MeshError::Refused(format!(
                "card {from}'s sender list has an entry no ring holds"
            ))
        })?;
        let mut st = m.stream_start(c.session.device(), &c.window, dir, bell, encoded, ring)?;
        if st.base() != lane.rung {
            return Err(MeshError::Refused(format!(
                "card {from}'s sender has sent {} transfers, its ops rang {}",
                st.base(),
                lane.rung
            )));
        }
        st.set_fault(
            match PROBE_STREAM_FAULT.load(std::sync::atomic::Ordering::Relaxed) {
                1 => Some(StreamFault::LimitEarly),
                2 => Some(StreamFault::SlotEarly),
                3 => Some(StreamFault::NoAdvance),
                _ => None,
            },
        );
        Ok(st)
    }

    /// Refill each stream as its sender sends, until every entry is written: E1 sends the rest
    /// with no host. Fails, naming the card, on a refill's error or a stall: no stream's
    /// sender has sent anything for [`STREAM_STALL`] (on the simulator, that many polls' cycles).
    fn stream(&mut self, streams: &mut [Option<QueueStream>]) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        let delay = PROBE_STREAM_DELAY.load(Relaxed);
        let mut quiet = std::time::Instant::now();
        let mut quiet_ticks = 0u64;
        loop {
            let mut pending = None;
            let mut moved = false;
            for (s, st) in streams.iter_mut().enumerate() {
                let Some(st) = st.as_mut().filter(|st| !st.written_all()) else {
                    continue;
                };
                pending.get_or_insert(s);
                let lane = &self.lanes[s];
                let c = &mut self.cards[lane.from];
                let before = st.sent();
                (lane.mover)
                    .stream_refill(c.session.device(), &c.window, st)
                    .map_err(|e| MeshError::Stream {
                        card: lane.from,
                        why: e.to_string(),
                    })?;
                moved |= st.sent() != before;
            }
            let Some(s) = pending else {
                return Ok(());
            };
            if moved {
                quiet = std::time::Instant::now();
                quiet_ticks = 0;
            }
            let stalled = match simulated {
                true => quiet_ticks > STREAM_STALL_TICKS,
                false => quiet.elapsed() > STREAM_STALL,
            };
            if stalled {
                let st = streams[s].as_ref().expect("pending");
                let from = self.lanes[s].from;
                let end = self.lanes[s].end_on(from);
                let c = &mut self.cards[from];
                let code = c
                    .session
                    .device()
                    .read32(&c.window, end.coord(), tt_isa::eth::mover::ERROR)
                    .map_err(LinkError::from)?;
                if std::env::var("TT_STALL_DUMP").is_ok_and(|v| v == "1") {
                    self.dump_ends();
                }
                return Err(MeshError::Stream {
                    card: from,
                    why: format!(
                        "its sender sent nothing for {} with {} of {} transfers written and {} \
                         sent (E1's error code {code})",
                        match simulated {
                            true => format!("{STREAM_STALL_TICKS} cycles"),
                            false => format!("{STREAM_STALL:?}"),
                        },
                        st.written(),
                        st.len(),
                        st.sent(),
                    ),
                });
            }
            if simulated {
                let ticks = tt_device::core_control::CYCLES_PER_POLL + delay;
                self.cards[0].session.device().tick(ticks);
                quiet_ticks += u64::from(ticks);
            } else if delay != 0 {
                std::thread::sleep(std::time::Duration::from_micros(u64::from(delay)));
            }
        }
    }

    /// Each card's Ethernet tiles' NoC #1 interface, on stderr (`TT_STALL_DUMP=1`): what E1
    /// had asked of the network when its exchange stalled.
    fn dump_ends(&mut self) {
        for (s, c) in self.cards.iter_mut().enumerate() {
            let on_card = self.lanes.iter().enumerate();
            for (l, lane) in on_card.filter(|(_, l)| l.ends().contains(&s)) {
                let end = lane.end_on(s);
                let state = Mover::niu1(c.session.device(), &c.window, end);
                eprintln!("card {s}, link {l}'s end, NoC #1: {state:x?}");
            }
        }
    }

    /// Cancel every card's exchange waits ([`STREAM_ABORT`]): each card's exchange op waits on
    /// its neighbours' units' [`ARRIVED`] words, and every credit poll reads that tile's abort word.
    fn abort_exchanges(&mut self) {
        for c in &mut self.cards {
            for &tile in &c.words {
                let _ = crate::channel::cancel(c.session.device(), &c.window, tile, STREAM_ABORT);
            }
        }
    }

    /// [`Mesh::replay`] once with every E1's trace ring on ([`meter`]): every card idle and
    /// every sender settled before and after, each sender's `SENT` read on either side, and
    /// the rings taken (a filled ring as its prefix). On the simulator, which does not model
    /// E1's counter, no ring is recorded: the records and the numbering alone. Slower than a
    /// replay (the host reads every ring): a meter, not a timing.
    pub fn replay_metered(&mut self, t: &MeshTrace) -> Result<MeteredReplay> {
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        self.sync()?;
        let before = self.senders_sent()?;
        if !simulated {
            self.set_e1_trace(true)?;
        }
        let replayed = self.replay(t).and_then(|()| self.sync());
        let rings = match simulated {
            true => None,
            false => {
                let taken = self.take_e1_trace_prefixes();
                let off = self.set_e1_trace(false);
                let taken = taken?;
                off?;
                Some(taken)
            }
        };
        replayed?;
        let after = self.senders_sent()?;
        let (rings, filled) = match rings {
            Some((r, f)) => (Some(r), f),
            None => (None, vec![[false; 2]; self.lanes.len()]),
        };
        Ok(MeteredReplay {
            exchanges: t.exchanges().to_vec(),
            first_seq: (self.lanes.iter().zip(&before))
                .map(|(l, n)| l.start_seq().wrapping_add(*n).wrapping_add(1))
                .collect(),
            sent: (after.iter().zip(&before))
                .map(|(a, b)| a.wrapping_sub(*b))
                .collect(),
            rings,
            filled,
        })
    }

    /// `f` on every card's session at once, card 0's on this thread and each
    /// other's on a thread of the mesh's own (started once, kept), where the
    /// transports allow it (silicon: each device its own file); one
    /// after the other, card 0 first, on a simulator (ttsim is one
    /// process-wide library and is not reentrant). Each card's result, in
    /// card order; a panic in any part is raised here once all ended.
    /// For the host's per-card work around a replay that need not wait for
    /// another card: its start, a trace's inputs written, its outputs read.
    pub fn each_card<R: Send>(&mut self, f: impl Fn(usize, &mut Session<T>) -> R + Sync) -> Vec<R> {
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        let sessions = self.cards.iter_mut().map(|c| &mut c.session);
        if simulated {
            return sessions.enumerate().map(|(c, s)| f(c, s)).collect();
        }
        let mut sessions: Vec<_> = sessions.collect();
        for c in self.workers.len() + 1..sessions.len() {
            self.workers.push(Worker::spawn(c));
        }
        fan(&self.workers, &mut sessions, &f)
    }

    /// [`Mesh::each_card`] on a pair: `[card 0's, card 1's]`.
    pub fn both_cards<R: Send>(
        &mut self,
        f: impl Fn(usize, &mut Session<T>) -> R + Sync,
    ) -> [R; 2] {
        assert_eq!(self.len(), 2, "a pair's two cards");
        pair(self.each_card(f))
    }
}

impl MeshTrace {
    /// The cards it is of, in the order its capture named them.
    pub fn cards(&self) -> &[usize] {
        &self.captured.cards
    }

    /// Each card's session trace, in the order of [`MeshTrace::cards`].
    pub fn traces(&self) -> &[TraceId] {
        &self.traces
    }

    /// Card `c`'s session trace, if it is of that card.
    pub fn on(&self, c: usize) -> Option<TraceId> {
        let i = self.cards().iter().position(|&of| of == c)?;
        Some(self.traces[i])
    }

    /// The capture's exchanges, in order, each with what its senders send ([`meter`]).
    pub fn exchanges(&self) -> &[ExchangeRecord] {
        &self.captured.exchanges
    }
}

impl<T: Transport> Mesh<T> {
    /// The Ethernet tiles the exchanges go over: a snapshot is of a mesh joined as this one.
    pub fn joined(&self) -> String {
        let links: Vec<_> = self.lanes.iter().map(|l| l.mover.link()).collect();
        format!("{links:?}")
    }

    /// `t` as [`Mesh::read_trace`] reads it, for a snapshot of every card
    /// (`Session::take_snapshot_beside`): which trace each card's is, and what its senders send.
    /// Refused where a transfer is not what a capture makes ([`pack`]).
    pub fn write_trace(&self, t: &MeshTrace, w: &mut Writer) -> Result<()> {
        w.len(t.traces.len());
        for (c, id) in t.cards().iter().zip(&t.traces) {
            w.len(*c);
            w.u64(id.raw());
        }
        for (list, lane) in t.captured.lists.iter().zip(&self.lanes) {
            w.len(list.len());
            for e in list {
                let made = match e {
                    Entry::Pieces { pieces, signal } => {
                        (*signal == arrived_at(lane.arrived)).then_some(pieces)
                    }
                    Entry::One(_) => None,
                };
                let ranges = made.and_then(|pieces| {
                    let ranges = pieces.iter().map(|p| match (p.src, p.dst) {
                        (Source::Dram(from), Dest::Dram(to)) => Some((from, to)),
                        _ => None,
                    });
                    ranges.collect::<Option<Vec<_>>>()
                });
                let ranges = ranges.ok_or_else(|| {
                    MeshError::Refused("a transfer a snapshot does not hold".into())
                })?;
                w.all(&ranges, |w, (from, to)| {
                    for r in [from, to] {
                        w.u64(r.channel().index().into());
                        w.u64(r.offset());
                    }
                    w.u64(from.len());
                });
            }
        }
        w.all(&t.captured.exchanges, |w, x| {
            w.text(&x.label);
            (x.transfers.iter().chain(&x.pieces)).for_each(|&n| w.u64(n.into()));
            (x.bytes.iter().chain(&x.tensor_bytes)).for_each(|&n| w.u64(n));
        });
        Ok(())
    }

    /// The trace [`Mesh::write_trace`] wrote, of a mesh [`Mesh::joined`] as this one, once each card has its
    /// half (`Session::put_read`). `None` where `r` is not whole.
    pub fn read_trace(&mut self, r: &mut Reader) -> Result<Option<MeshTrace>> {
        let mut channels = Vec::new();
        for (c, card) in self.cards.iter_mut().enumerate() {
            channels.push(card.session.dram_channels().map_err(on(c))?);
        }
        let (n, lanes) = (self.lanes.len(), &self.lanes);
        let read = |r: &mut Reader| {
            let of = r.all(|r| {
                let c = r.size().filter(|&c| c < channels.len())?;
                Some((c, TraceId::from_raw(r.u64()?)))
            })?;
            let (cards, traces) = of.into_iter().unzip();
            let place = |r: &mut Reader, c: usize| {
                let (channel, at) = (r.u64()?, r.u64()?);
                let mut of = channels[c].iter();
                let channel = of.find(|k| u64::from(k.index()) == channel)?;
                Some((*channel, at))
            };
            let list = |r: &mut Reader, lane: &Lane| {
                r.all(|r| {
                    let pieces = r.all(|r| {
                        let (from, to, len) = (place(r, lane.from)?, place(r, lane.to)?, r.u64()?);
                        Some(Piece {
                            src: Source::Dram(from.0.range(from.1, len)?),
                            dst: Dest::Dram(to.0.range(to.1, len)?),
                            len: len.try_into().ok()?,
                        })
                    })?;
                    let signal = arrived_at(lane.arrived);
                    Some(Entry::Pieces { pieces, signal })
                })
            };
            let lists: Option<Vec<_>> = lanes.iter().map(|l| list(r, l)).collect();
            let lists = lists?;
            let exchanges = r.all(|r| {
                let label = r.text()?.into();
                let counts = |r: &mut Reader| (0..n).map(|_| r.u32()).collect::<Option<Vec<_>>>();
                let (transfers, pieces) = (counts(r)?, counts(r)?);
                let sizes = |r: &mut Reader| (0..n).map(|_| r.u64()).collect::<Option<Vec<_>>>();
                let (bytes, tensor_bytes) = (sizes(r)?, sizes(r)?);
                Some(ExchangeRecord {
                    label,
                    transfers,
                    pieces,
                    bytes,
                    tensor_bytes,
                })
            })?;
            let captured = Captured {
                cards,
                lists,
                exchanges,
            };
            Some((traces, captured))
        };
        Ok(read(r).map(|(traces, captured)| {
            let id = self.next_trace;
            self.next_trace += 1;
            MeshTrace {
                traces,
                captured,
                id,
            }
        }))
    }

    /// Release a mesh trace's session traces.
    pub fn release(&mut self, t: MeshTrace) -> Result<()> {
        for l in &mut self.lanes {
            if l.loaded == Some(t.id) {
                l.loaded = None;
            }
        }
        for (&c, &id) in t.cards().iter().zip(&t.traces) {
            self.cards[c].session.release_trace(id).map_err(on(c))?;
        }
        Ok(())
    }

    /// Hold card `r`'s receiving E1s in reset: nothing sent to card `r` lands
    /// (a negative control's broken link). The mesh cannot exchange again.
    #[doc(hidden)]
    pub fn park_receiver(&mut self, r: usize) -> Result<()> {
        for lane in self.lanes.iter().filter(|l| l.to == r) {
            let c = &mut self.cards[r];
            (c.session.device())
                .park_e1(&c.window, lane.end_on(r))
                .map_err(LinkError::from)?;
        }
        Ok(())
    }

    /// The exchange's op with no transfer, on each card
    /// (`docs/guide/multi-card.md`): the same three entries on unit 0,
    /// `CREDIT` [`ARRIVED`] by one, `WAIT_CREDIT` for it, `CREDIT` it back
    /// down, so the wait is met at once and no E1 is involved. A trace of
    /// these times the op and its barrier alone.
    #[doc(hidden)]
    pub fn null_exchange(&mut self) -> Result<()> {
        for (c, card) in self.cards.iter_mut().enumerate() {
            // Each card's op waits only for its own word.
            let (x, y) = (card.words[0].x() as u32, card.words[0].y() as u32);
            let arrived = tt_isa::dm::credit_word(ARRIVED);
            let entries = vec![
                [tt_isa::dm::op::CREDIT, x, y, arrived, 1, 0, 0, 0],
                [tt_isa::dm::op::WAIT_CREDIT, arrived, 1, 0, 0, 0, 0, 0],
                [
                    tt_isa::dm::op::CREDIT,
                    x,
                    y,
                    arrived,
                    1u32.wrapping_neg(),
                    0,
                    0,
                    0,
                ],
            ];
            let what = "mesh exchange, no transfer";
            let jobs = signal_jobs(what, vec![entries]);
            signal_op(&mut card.session, jobs, OpDesc::new(what, [], [])).map_err(on(c))?;
        }
        let n = self.lanes.len();
        self.captured(vec![Vec::new(); n], vec![0; n]);
        Ok(())
    }

    /// Start (`on`) or stop recording at every E1 of the mesh (`mover::TRACE`,
    /// each E1's own cycle counter). Only between exchanges: call
    /// [`Mesh::settle`] first. Silicon-only (ttsim does not model the counter).
    pub fn set_e1_trace(&mut self, on: bool) -> Result<()> {
        for lane in &mut self.lanes {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let c = &mut self.cards[card];
                lane.mover
                    .set_trace(c.session.device(), &c.window, end, on)?;
            }
        }
        Ok(())
    }

    /// What every E1 recorded since [`Mesh::set_e1_trace`]: `[l][0]` lane `l`'s
    /// sending end, `[l][1]` its receiving end.
    pub fn take_e1_traces(&mut self) -> Result<E1Rings> {
        let mut out: E1Rings = vec![Default::default(); self.lanes.len()];
        for (s, lane) in self.lanes.iter_mut().enumerate() {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let c = &mut self.cards[card];
                let t = lane.mover.take_trace(c.session.device(), &c.window, end)?;
                out[s][usize::from(card != lane.from)] = t;
            }
        }
        Ok(out)
    }

    /// [`Mesh::take_e1_traces`], a ring that filled returned as the prefix it holds, flagged
    /// (`[l][0]` lane `l`'s sending end, `[l][1]` the receiving end).
    pub fn take_e1_trace_prefixes(&mut self) -> Result<(E1Rings, Vec<[bool; 2]>)> {
        let mut out: E1Rings = vec![Default::default(); self.lanes.len()];
        let mut filled = vec![[false; 2]; self.lanes.len()];
        for (s, lane) in self.lanes.iter_mut().enumerate() {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let c = &mut self.cards[card];
                let (t, full) =
                    (lane.mover).take_trace_prefix(c.session.device(), &c.window, end)?;
                out[s][usize::from(card != lane.from)] = t;
                filled[s][usize::from(card != lane.from)] = full;
            }
        }
        Ok((out, filled))
    }

    /// The most bytes one transfer of an exchange takes ([`Mover::max_transfer`], all alike).
    fn max_transfer(&self) -> u32 {
        self.lanes[0].mover.max_transfer()
    }

    /// Each sender's `queue::ISSUED`: the number of its last transfer.
    fn senders_sent(&mut self) -> Result<Vec<u32>> {
        let mut out = vec![0; self.lanes.len()];
        for (lane, sent) in self.lanes.iter().zip(&mut out) {
            let end = lane.end_on(lane.from);
            let c = &mut self.cards[lane.from];
            *sent = c
                .session
                .device()
                .read32(&c.window, end.coord(), tt_isa::eth::mover::queue::ISSUED)
                .map_err(LinkError::from)?;
        }
        Ok(out)
    }

    /// Wait for every card's ops and every sender.
    pub fn sync(&mut self) -> Result<()> {
        for c in 0..self.len() {
            if let Err(error) = self.cards[c].session.sync() {
                return Err(self.named(c, error));
            }
        }
        self.settle()
    }

    /// Card `c`'s failed sync, as a [`MeshError::Anomaly`] if an E1 of the mesh stopped on a
    /// record or acknowledgement out of sequence -- the abort word of a unit that faces a
    /// neighbour holds `mover::ANOMALY_ABORT` (only an E1 writes it), or an end's `ERROR` is
    /// `RECORD_SEQ` or `ACK_SEQ` (an abort a later packet cleared, or another card's E1, which
    /// cannot write this card's word) -- and the mesh then stopped; else as it came. Read on a
    /// failure's path only.
    fn named(&mut self, c: usize, error: TensorError) -> MeshError {
        use tt_isa::eth::mover;
        let card = &mut self.cards[c];
        let mut aborted = Vec::new();
        for (p, &unit) in card.words.iter().enumerate() {
            let d = card.session.device();
            let word = d.read32(&card.window, unit, tt_isa::dataflow::ABORT);
            if word.ok() == Some(mover::ANOMALY_ABORT) {
                aborted.push(format!("its unit {p}'s waits cancelled (ANOMALY_ABORT)"));
            }
        }
        let mut stopped = Vec::new();
        for (l, lane) in self.lanes.iter().enumerate() {
            for card in [lane.from, lane.to] {
                let k = &mut self.cards[card];
                let end = lane.end_on(card);
                let Ok(st) = Mover::state(k.session.device(), &k.window, end) else {
                    continue;
                };
                if st.error == mover::error::RECORD_SEQ || st.error == mover::error::ACK_SEQ {
                    stopped.push(format!(
                        "link {l}'s {} on card {card} stopped with code {} ({}), expected \
                         {:#x}, got {:#x}",
                        lane.role(card),
                        st.error,
                        mover::error::name(st.error),
                        st.anomaly[0],
                        st.anomaly[1]
                    ));
                }
            }
        }
        if aborted.is_empty() && stopped.is_empty() {
            return on(c)(error);
        }
        let abort = match aborted.is_empty() {
            false => aborted.join(", "),
            true => "none of its units aborted".into(),
        };
        let why = format!("{}; {abort}; its sync: {error}", stopped.join("; "));
        self.stopped = Some(format!("card {c}'s E1 anomaly: {why}"));
        MeshError::Anomaly { card: c, why }
    }
}

/// The window of a mesh's links (`queue::WINDOW`): transfers of 64 KiB, four under way.
const LINK_WINDOW: u32 = 4;

/// The transfers by which card `sender` copies each pair's first tensor's tile slots into the
/// second's, on the other card: each slot merged into an earlier range that it extends on both sides
/// (interleaved tensors of one layout: a channel's slots, one range), the ranges cut to whole
/// transfers dealt over the channels ([`deal`]), and what is left gathered as pieces into vectored
/// entries ([`pack`]). Each entry signals the receiving card's [`ARRIVED`] word once.
fn transfers_many(
    pairs: &[(&DramTensor, &DramTensor)],
    words: NocCoord<Noc0>,
    max: u32,
    sender: usize,
) -> Vec<Entry> {
    let mut ranges = Vec::new();
    for (t, o) in pairs {
        ranges.extend(slot_ranges(t, o));
    }
    packed(ranges, words, max, sender)
}

/// `ranges` as entries: whole transfers first ([`deal`]), then what is left, in even shares.
fn packed(ranges: Ranges, words: NocCoord<Noc0>, max: u32, sender: usize) -> Vec<Entry> {
    let (whole, rest) = deal(ranges, max, sender);
    let share = even_share(&rest, max);
    let mut entries = pack(whole, words, max.into());
    entries.extend(pack(rest, words, share));
    entries
}

type Ranges = Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)>;

/// `ranges` cut to whole transfers of `max` bytes, taken from each range in turn, and what is left of
/// each. A range is one channel's, on both cards, and a link has the next transfer's reads and the
/// last one's writes under way at once (`queue::WINDOW`): in the ranges' own order those would all be
/// one channel's. Every other card begins half the ranges on, for its reads are at the memory that a
/// neighbour's transfers are written to.
fn deal(mut ranges: Ranges, max: u32, sender: usize) -> (Ranges, Ranges) {
    // Room for the piece, and for data that begins off a 64-byte line.
    let whole = u64::from(max) / 64 * 64 - 64;
    let half = ranges.len() / 2;
    ranges.rotate_left(if sender % 2 == 0 { 0 } else { half });
    let part = |(src, dst): &(tt_isa::dram::DramRange, tt_isa::dram::DramRange), at, len| {
        let of = |r: &tt_isa::dram::DramRange| r.channel().range(r.offset() + at, len);
        (of(src).expect("inside"), of(dst).expect("inside"))
    };
    let (mut out, mut rest) = (Vec::new(), Vec::new());
    for k in 0..ranges
        .iter()
        .map(|(s, _)| s.len() / whole)
        .max()
        .unwrap_or(0)
    {
        let long = ranges.iter().filter(|(s, _)| s.len() / whole > k);
        out.extend(long.map(|r| part(r, k * whole, whole)));
    }
    for r in &ranges {
        let (len, done) = (r.0.len(), r.0.len() / whole * whole);
        if len > done {
            rest.push(part(r, done, len - done));
        }
    }
    (out, rest)
}

/// The bytes of `tensors`' tile slots.
fn slot_bytes<'a>(tensors: impl IntoIterator<Item = &'a DramTensor>) -> u64 {
    tensors
        .into_iter()
        .map(|t| {
            let [rt, ct] = t.grid();
            (0..rt)
                .flat_map(|r| (0..ct).map(move |c| (r, c)))
                .map(|(r, c)| t.tile(r, c).len())
                .sum::<u64>()
        })
        .sum()
}

/// `t`'s slots and `o`'s, merged into ranges each slot extends on both sides
/// (of any length: [`pack`] cuts them to its transfers).
fn slot_ranges(
    t: &DramTensor,
    o: &DramTensor,
) -> Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)> {
    let mut ranges: Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)> = Vec::new();
    let [rt, ct] = t.grid();
    for r in 0..rt {
        for c in 0..ct {
            let (src, dst) = (t.tile(r, c), o.tile(r, c));
            if let Some((a, b)) = ranges.iter_mut().rev().find(|(a, b)| {
                a.channel() == src.channel()
                    && b.channel() == dst.channel()
                    && a.offset() + a.len() == src.offset()
                    && b.offset() + b.len() == dst.offset()
            }) {
                *a = a
                    .channel()
                    .range(a.offset(), a.len() + src.len())
                    .expect("adjacent source slots");
                *b = b
                    .channel()
                    .range(b.offset(), b.len() + dst.len())
                    .expect("adjacent destination slots");
            } else {
                ranges.push((src, dst));
            }
        }
    }
    ranges
}

/// A list's entries and the pieces its vectored entries name.
fn list_size<'a>(list: impl Iterator<Item = &'a Entry>) -> (u32, u32) {
    list.fold((0, 0), |(e, p), x| match x {
        Entry::One(_) => (e + 1, p),
        Entry::Pieces { pieces, .. } => (e + 1, p + pieces.len() as u32),
    })
}

/// The descriptor bytes a sender's list of `(entries, pieces)` takes ([`list_size`]).
fn list_bytes((entries, pieces): (u32, u32)) -> u64 {
    u64::from(entries) * tt_isa::eth::mover::queue::ENTRY_BYTES
        + u64::from(pieces) * tt_isa::eth::mover::queue::PIECE_BYTES
}

/// The most pieces a mesh trace's sender list may hold, for gates of a capture refused by its
/// exchanges ([`probe_list_pieces`]); `u32::MAX`: only the descriptors' room.
static PROBE_LIST_PIECES: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// A probe: refuse a capture's exchange once a sender's list would hold more than `max` pieces,
/// as the descriptors' room refuses it (`None`: the room alone). Process-wide; for gates of the
/// refusal's path on the simulator, whose captures are too small to meet the room.
#[doc(hidden)]
pub fn probe_list_pieces(max: Option<u32>) {
    PROBE_LIST_PIECES.store(
        max.unwrap_or(u32::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// A streamed replay fails when no stream's sender has sent anything for this long, its cards
/// running: longer than any op between two exchanges.
const STREAM_STALL: std::time::Duration = std::time::Duration::from_secs(10);
/// [`STREAM_STALL`] on the simulator, in cycles.
const STREAM_STALL_TICKS: u64 = 10_000_000;

/// A probe: stream every mesh trace's sender list through a ring of this many slots (0: only a
/// list the region does not hold whole, through its own ring).
static PROBE_STREAM_SLOTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// A probe: the streams' hazard-rule mutation (1 `LimitEarly`, 2 `SlotEarly`, 3 `NoAdvance`).
static PROBE_STREAM_FAULT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// A probe: a slower refill, this many more cycles between polls on the simulator (µs on a card).
static PROBE_STREAM_DELAY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A probe: stream every mesh trace's sender lists through rings of `slots` slots (`None`: only
/// lists the region does not hold, through their own), with `fault` mutating the hazard rule and
/// `delay` more cycles between refills. Process-wide; for gates on the simulator, whose captures
/// are too small to outgrow the region.
#[doc(hidden)]
pub fn probe_stream(slots: Option<u32>, fault: Option<StreamFault>, delay: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    PROBE_STREAM_SLOTS.store(slots.unwrap_or(0), Relaxed);
    PROBE_STREAM_FAULT.store(
        match fault {
            None => 0,
            Some(StreamFault::LimitEarly) => 1,
            Some(StreamFault::SlotEarly) => 2,
            Some(StreamFault::NoAdvance) => 3,
        },
        Relaxed,
    );
    PROBE_STREAM_DELAY.store(delay, Relaxed);
}

/// The least a range is cut to fill the rest of a transfer: a shorter tail
/// starts the next transfer instead (a piece costs a descriptor and a request).
const CUT_MIN: u64 = 2048;

/// What to fill each transfer of `ranges` to: at most `max`, and where they take several, an even
/// share of the whole, so that they pass one another under way (`queue::WINDOW`) instead of the last
/// one following with a few bytes. A share leaves room for a cut's piece and what a cut rounds off.
fn even_share(ranges: &[(tt_isa::dram::DramRange, tt_isa::dram::DramRange)], max: u32) -> u64 {
    let max = u64::from(max);
    let piece = tt_isa::eth::mover::queue::PIECE_BYTES;
    let bytes: u64 = ranges.iter().map(|(src, _)| src.len() + piece).sum();
    let share = |n: u64| bytes.div_ceil(n) + piece + CUT_MIN + 64;
    // Nothing left to send (a one-way hop's receiver, ranges of whole transfers) is one share.
    let n = (bytes.div_ceil(max).max(1)..).find(|&n| n == 1 || share(n) <= max);
    match n {
        Some(n) if n > 1 => share(n),
        _ => max,
    }
}

/// Ranges as pieces of vectored entries, each filled to one transfer
/// (`max` bytes, its data and its pieces), a range cut at a multiple of
/// 64 bytes where it does not fit whole; each entry signals the receiving
/// card's [`ARRIVED`] word once. Full transfers: fewer of them, each one fixed
/// cost, and pieces only where a range crosses one.
fn pack(
    ranges: Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)>,
    words: NocCoord<Noc0>,
    max: u64,
) -> Vec<Entry> {
    use crate::link::vectored_bytes;
    let signal = arrived_at(words);
    let piece =
        |src: tt_isa::dram::DramRange, dst: tt_isa::dram::DramRange, at: u64, len: u64| Piece {
            src: Source::Dram(src.channel().range(src.offset() + at, len).expect("inside")),
            dst: Dest::Dram(dst.channel().range(dst.offset() + at, len).expect("inside")),
            len: len as u32,
        };
    let mut entries = Vec::new();
    let mut pieces: Vec<Piece> = Vec::new();
    for (src, dst) in ranges {
        let mut at = 0u64;
        while at < src.len() {
            let rest = src.len() - at;
            // The most of the rest this entry takes: all of it, or a cut.
            let room = max
                .saturating_sub(vectored_bytes(&pieces) + tt_isa::eth::mover::queue::PIECE_BYTES);
            let mut take = if rest <= room { rest } else { room / 64 * 64 };
            loop {
                pieces.push(piece(src, dst, at, take));
                let fits = vectored_bytes(&pieces) <= max;
                pieces.pop();
                if fits || take < 64 {
                    break;
                }
                take = (take - 64) / 64 * 64;
            }
            let fits = take > 0 && {
                pieces.push(piece(src, dst, at, take));
                let ok = vectored_bytes(&pieces) <= max;
                pieces.pop();
                ok
            };
            if fits && (take == rest || take >= CUT_MIN || pieces.is_empty()) {
                pieces.push(piece(src, dst, at, take));
                at += take;
                if take == rest {
                    continue;
                }
            }
            assert!(!pieces.is_empty(), "a piece always fits an empty transfer");
            entries.push(Entry::Pieces {
                pieces: std::mem::take(&mut pieces),
                signal,
            });
        }
    }
    if !pieces.is_empty() {
        entries.push(Entry::Pieces { pieces, signal });
    }
    entries
}

impl<T: Transport> Drop for Mesh<T> {
    /// Park every E1 the mesh started, before the sessions close: a queue
    /// left loaded would go on reading its doorbell over the NoC.
    fn drop(&mut self) {
        for lane in &self.lanes {
            for card in lane.ends() {
                let tile = lane.end_on(card);
                let c = &mut self.cards[card];
                let _ = crate::link::park_quiesced(c.session.device(), &c.window, tile);
            }
        }
    }
}

/// The jobs of a card's exchange op: `entries[p]` on its neighbour `p`'s unit; none where the card
/// neither sends nor receives. A neighbour with nothing to do past the last with something has none.
fn signal_jobs(what: &'static str, mut entries: Vec<Vec<[u32; 8]>>) -> Vec<Vec<Step>> {
    while entries.last().is_some_and(|e| e.is_empty()) {
        entries.pop();
    }
    let job = |entries: Vec<[u32; 8]>| match entries.is_empty() {
        true => Vec::new(),
        false => vec![Step::List { what, entries }],
    };
    entries.into_iter().map(job).collect()
}

/// Submit a card's exchange op: `jobs` on its first units, which only ring and wait on the
/// card's credit words (fixed L1, `tt_isa::dm::credit_word`), never in `DATA`. Its record says
/// so (`crate::l1::note_planned`, `DATA.base`): a capture holding it can then be planned for L1
/// residency and keep a region (`Session::set_residency`), which an op of unknown layout refuses.
fn signal_op<T: Transport>(
    session: &mut Session<T>,
    jobs: Vec<Vec<Step>>,
    desc: OpDesc,
) -> std::result::Result<(), TensorError> {
    let none = tt_isa::l1::DATA.base;
    crate::l1::note_planned(crate::l1::Planned {
        top: none,
        need: none,
    });
    session.submit_jobs_on_first(jobs, desc)
}

/// A card's entries for one exchange with a neighbour, whose words are at `words`: ring its sender
/// by `k_out`, wait for `k_in` arrivals and take them back off the count.
fn exchange_entries(words: NocCoord<Noc0>, k_out: u32, k_in: u32) -> Vec<[u32; 8]> {
    let (x, y) = (words.x() as u32, words.y() as u32);
    let (bell, arrived) = (
        tt_isa::dm::credit_word(BELL),
        tt_isa::dm::credit_word(ARRIVED),
    );
    let mut entries = Vec::new();
    if k_out > 0 {
        entries.push([tt_isa::dm::op::CREDIT, x, y, bell, k_out, 0, 0, 0]);
    }
    if k_in > 0 {
        entries.push([tt_isa::dm::op::WAIT_CREDIT, arrived, k_in, 0, 0, 0, 0, 0]);
        entries.push([
            tt_isa::dm::op::CREDIT,
            x,
            y,
            arrived,
            k_in.wrapping_neg(),
            0,
            0,
            0,
        ]);
    }
    entries
}

#[cfg(test)]
mod worker {
    use super::{fan, Worker};

    #[test]
    fn the_parts_run_at_once_on_kept_threads() {
        for n in 1..=4 {
            let w: Vec<Worker> = (1..n).map(Worker::spawn).collect();
            let mut items = vec![vec![0u32]; n];
            // Each part waits for the others: run one after the other, this
            // would never return.
            let meet = std::sync::Barrier::new(n);
            let ids = fan(
                &w,
                &mut items.iter_mut().collect::<Vec<_>>(),
                &|c, v: &mut Vec<u32>| {
                    meet.wait();
                    v.push(c as u32);
                    std::thread::current().id()
                },
            );
            let distinct: std::collections::HashSet<_> = ids.iter().collect();
            assert_eq!(distinct.len(), n);
            for (c, v) in items.iter().enumerate() {
                assert_eq!(v, &[0, c as u32]);
            }
            // The same threads every call.
            for _ in 0..1000 {
                let mut items = vec![0u32; n];
                let again = fan(&w, &mut items.iter_mut().collect::<Vec<_>>(), &|_, _| {
                    std::thread::current().id()
                });
                assert_eq!(again, ids);
            }
        }
    }

    #[test]
    fn a_panic_in_any_part_is_raised_after_all_end() {
        let w: Vec<Worker> = (1..3).map(Worker::spawn).collect();
        for bad in [0usize, 1, 2] {
            let ended = std::sync::atomic::AtomicU32::new(0);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fan(&w, &mut [&mut (), &mut (), &mut ()], &|c, _| {
                    if c == bad {
                        panic!("part {c}");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                })
            }));
            assert!(r.is_err(), "part {bad}'s panic");
            // The other parts had finished before the panic left `fan`.
            assert_eq!(ended.load(std::sync::atomic::Ordering::SeqCst), 2);
        }
        // The workers survive a panic in their parts.
        let got = fan(&w, &mut [&mut 1u8, &mut 2, &mut 3], &|_, v| *v);
        assert_eq!(got, [1, 2, 3]);
    }
}

#[cfg(test)]
mod packing {
    use super::{list_size, packed, Entry, Source};
    use tt_isa::dram::{Dram, DramRange};
    use tt_isa::eth::mover::{queue, MAX_LEN};
    use tt_isa::noc::{Noc0, NocCoord};

    /// Each of the eight channels' run of `per` bytes, source and destination alike.
    fn runs(per: u64) -> Vec<(DramRange, DramRange)> {
        let dram = Dram::from_usable_mask(0xFF);
        dram.channels()
            .map(|c| {
                (
                    c.range(0x1000, per).unwrap(),
                    c.range(0x80_0000, per).unwrap(),
                )
            })
            .collect()
    }

    /// A piece's channel and offset on the sending card, those on the receiving one, and its bytes.
    type Moved = (u8, u64, u8, u64, u64);

    /// Every piece, by transfer.
    fn moved(entries: &[Entry]) -> Vec<Vec<Moved>> {
        let piece = |p: &crate::link::Piece| {
            let (Source::Dram(s), crate::link::Dest::Dram(d)) = (p.src, p.dst) else {
                panic!("GDDR to GDDR")
            };
            assert_eq!(s.len(), d.len());
            let (from, to) = (s.channel().index(), d.channel().index());
            (from, s.offset(), to, d.offset(), s.len())
        };
        let pieces = |e: &Entry| match e {
            Entry::Pieces { pieces, .. } => pieces.iter().map(piece).collect(),
            Entry::One(_) => panic!("vectored entries only"),
        };
        entries.iter().map(pieces).collect()
    }

    /// Every byte of `want` goes once to its place, each transfer within `max`.
    fn check(entries: &[Entry], want: &[(DramRange, DramRange)], max: u32) {
        assert!(sizes(entries).iter().all(|&b| b <= u64::from(max)));
        let mut got: Vec<_> = moved(entries).concat();
        got.sort();
        for (s, d) in want {
            let (from, to) = (s.channel().index(), d.channel().index());
            let mut at = 0;
            while at < s.len() {
                let next = (from, s.offset() + at, to, d.offset() + at);
                let i = got.iter().position(|g| (g.0, g.1, g.2, g.3) == next);
                at += got
                    .remove(i.expect("the range's next byte in some piece"))
                    .4;
            }
            assert_eq!(at, s.len());
        }
        assert!(got.is_empty(), "{got:?} beside the ranges");
    }

    #[test]
    fn transfers_are_filled_and_ranges_cut_only_across_them() {
        let words = NocCoord::<Noc0>::new(1, 2).unwrap();
        // A decode row's half of a gate|up product: 8 runs of 16 BF16 tiles (32 KiB).
        let small = runs(16 * 2048);
        let e = packed(small.clone(), words, MAX_LEN, 0);
        check(&e, &small, MAX_LEN);
        assert_eq!(e.len(), 3, "256 KiB in three transfers");
        assert!(list_size(e.iter()).1 <= 8 + 2, "a cut a transfer at most");
        // The 1.7B's F32 logits half: 8 runs of 96 tiles (384 KiB), past one transfer each, 3 MiB
        // in transfers of 128 KiB and of a window's slot.
        let big = runs(96 * 4096);
        for (max, transfers) in [(MAX_LEN, 25), (queue::window_slot_bytes(4), 49)] {
            let e = packed(big.clone(), words, max, 0);
            check(&e, &big, max);
            let (entries, pieces) = list_size(e.iter());
            assert_eq!(entries, transfers, "3 MiB in transfers of {max} bytes");
            assert!(pieces <= 8 + entries, "{pieces} pieces");
        }
        // 64 KiB of tiles, with their pieces a little past one slot: two halves, not one and a rest.
        let tiles = runs(8192);
        let e = packed(tiles.clone(), words, queue::window_slot_bytes(4), 0);
        check(&e, &tiles, queue::window_slot_bytes(4));
        let halves = sizes(&e);
        assert_eq!(halves.len(), 2);
        assert!(halves.iter().all(|&b| b > 28 * 1024), "{halves:?}");
    }

    #[test]
    fn a_card_with_nothing_left_to_send_has_no_transfer_for_it() {
        let words = NocCoord::<Noc0>::new(1, 2).unwrap();
        let max = queue::window_slot_bytes(4);
        // A one-way hop, either way: the receiving card's side of the exchange.
        for sender in 0..2 {
            assert!(packed(Vec::new(), words, max, sender).is_empty());
        }
        // Ranges of exactly two whole transfers each (`deal`), with nothing over.
        let whole = runs(2 * (u64::from(max) - 64));
        let e = packed(whole.clone(), words, max, 0);
        check(&e, &whole, max);
        assert_eq!(e.len(), 16);
    }

    #[test]
    fn transfers_under_way_together_are_on_different_channels() {
        let words = NocCoord::<Noc0>::new(1, 2).unwrap();
        // A chunk's exchange: 960 rows by 3,328, F32, 1.6 MB a channel.
        let ranges = runs(390 * 4096);
        let cards = [0, 1].map(|s| packed(ranges.clone(), words, MAX_LEN, s));
        let first = |e: &[Entry]| -> Vec<u8> {
            let whole = moved(e).into_iter().filter(|p| p.len() == 1);
            whole.map(|p| p[0].0).collect()
        };
        for e in &cards {
            check(e, &ranges, MAX_LEN);
            assert_eq!(e.len(), 98, "a transfer more than the bytes need at most");
        }
        let [a, b] = cards.each_ref().map(|e| first(e.as_slice()));
        assert!(a.len() >= 96);
        for n in 0..96 {
            // Three in a row of one card, and the other card's at the same place.
            assert_eq!(a[n], n as u8 % 8);
            assert_eq!(b[n], (n as u8 + 4) % 8);
        }
    }

    fn sizes(entries: &[Entry]) -> Vec<u64> {
        entries
            .iter()
            .map(|e| match e {
                Entry::Pieces { pieces, .. } => crate::link::vectored_bytes(pieces),
                Entry::One(_) => panic!("vectored entries only"),
            })
            .collect()
    }
}
