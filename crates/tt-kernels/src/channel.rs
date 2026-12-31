//! Channels: the edges of a dataflow graph (L2 of `docs/learnings/dataflow-compiler.md`, §5 and §7).
//!
//! A channel has one producer and any number of consumers, a depth (the pages it holds at once,
//! which is the credits its reverse edge starts with) and a page. Its kind says how its data and
//! its credits move:
//!
//! - [`Kind::Local`]: within one tile, the in-core streams of [`tt_isa::dataflow`]. Its counters
//!   are the stream's fixed words, and a credit is a `CB` entry (`dm::op::CB`) of the role that owns
//!   the action.
//! - [`Kind::Remote`]: from one tile's L1 to another's. The producer writes a page into the
//!   consumer's L1 and then credits it with a NoC atomic increment, sent after the page's write
//!   acknowledgements (T7); the consumer waits on its own word.
//! - [`Kind::Broadcast`]: one page multicast to a rectangle of consumers, each credited.
//! - [`Kind::Gddr`]: a page through GDDR, credited to the tile that reads it back.
//! - [`Kind::Roles`]: within one tile, from one of its roles to another through `Dst` or L1,
//!   credited by the body's own semaphores: it has no words of its own.
//!
//! The local kind is what every op emits today; this module is where its words are made
//! ([`Channel::credit`]), so a stream's credits are written in one place. Each op's channels are
//! checked as a [`Graph`] before its jobs are lowered (`tile_op::channels`).

use tt_isa::dataflow::{Action, Endpoint, Stream};
use tt_isa::dm::words;
use tt_isa::format::TileFormat;

mod graph;
#[cfg(any(test, feature = "test-probes"))]
mod ring;

pub use graph::Graph;
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub use ring::{prepare, stalled, Ring, RingError, Slots, Stall};

/// What one token of a channel carries.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Page {
    /// One compute-sized batch: the operands or results of one kernel launch, whatever their
    /// tiles. The in-core streams count these today.
    Batch,
    /// `tiles` tiles of `format`, each in a slot of [`TileFormat::slot_bytes`].
    Tiles { format: TileFormat, tiles: u16 },
}

impl Page {
    /// The L1 bytes one page takes, if its size is known.
    pub fn bytes(self) -> Option<u64> {
        match self {
            Page::Batch => None,
            Page::Tiles { format, tiles } => Some(format.slot_bytes() * u64::from(tiles)),
        }
    }
}

/// How a channel's data and credits move.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Kind {
    /// Within one tile: one of the in-core streams.
    Local(Stream),
    /// From one tile's L1 to another's, credited by a NoC atomic increment.
    Remote,
    /// Multicast to a rectangle of tiles, each consumer credited.
    Broadcast,
    /// Through GDDR, credited to the reader.
    Gddr,
    /// Within one tile, between two of its roles (an unpacked batch to the packer, a partial
    /// packed for the next chunk's unpack), credited by the body's own semaphores.
    Roles,
}

/// One end of a channel: the role on a unit that produces or consumes it, and how many tokens it
/// moves each time it fires.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct End {
    /// The session unit (an index into its tiles).
    pub unit: usize,
    pub endpoint: Endpoint,
    /// Tokens produced or consumed a firing.
    pub tokens: u32,
}

/// A bounded channel.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Channel {
    pub producer: End,
    pub consumers: Vec<End>,
    /// Pages held at once: the credits the reverse edge starts with.
    pub depth: u16,
    /// Pages held before the first firing (at most `depth`): a chain's first link, which takes
    /// none from the last (synchronous dataflow's delay tokens).
    pub initial: u16,
    pub page: Page,
    pub kind: Kind,
}

/// The most pages a channel holds at once: the in-core streams' counters are 16 bits, compared
/// by signed difference.
pub const MAX_DEPTH: u16 = 0x7FFF;

impl Channel {
    /// The in-core stream `stream` on `unit`, `depth` batches deep, one batch a firing.
    pub fn local(unit: usize, stream: Stream, depth: u16) -> Self {
        assert!(
            (1..=MAX_DEPTH).contains(&depth),
            "a {stream:?} stream of depth {depth}"
        );
        let end = |endpoint| End {
            unit,
            endpoint,
            tokens: 1,
        };
        Channel {
            producer: end(stream.producer()),
            consumers: vec![end(stream.consumer())],
            depth,
            initial: 0,
            page: Page::Batch,
            kind: Kind::Local(stream),
        }
    }

    /// The mover entry that performs `action` on a local channel: a [`words::Buffer`].
    /// Which role may run it is the stream's ([`tt_isa::dataflow::Channel::permits`]).
    ///
    /// # Panics
    ///
    /// On a channel that is not [`Kind::Local`]: its credits are not `CB` entries.
    pub fn credit(&self, action: Action) -> [u32; 8] {
        let Kind::Local(stream) = self.kind else {
            panic!("a {:?} channel's credits are not CB entries", self.kind)
        };
        words::Buffer {
            stream,
            action,
            capacity: u32::from(self.depth),
        }
        .encode()
    }

    /// The local counters' address on the tile: received, then consumed.
    pub fn counters(&self) -> Option<u64> {
        match self.kind {
            Kind::Local(stream) => Some(stream.address()),
            _ => None,
        }
    }
}

/// Why a [`Graph`] is refused.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ChannelError {
    /// A channel that holds nothing or carries nothing, or that starts with more than it holds.
    #[error("{0}")]
    Invalid(String),
    /// A graph whose rates admit no repeating schedule: channel `channel` (an index into the
    /// graph's) cannot carry what its producer makes as often as its consumer takes it.
    #[error("channel {channel}'s rates admit no repeating schedule")]
    Unbalanced { channel: usize },
    /// A graph that stops before one iteration completes: every process in `blocked` waits for
    /// data or room no other process can give.
    #[error("the graph deadlocks: {blocked:?} each wait for data or room")]
    Deadlock { blocked: Vec<(usize, Endpoint)> },
}

/// Cancel what waits on `tile`'s credits and streams: its abort word ([`tt_isa::dataflow::ABORT`]),
/// which every credit poll reads. The waiting list fails with `code`; a packet that starts later
/// clears the word.
pub fn cancel<T: tt_device::Transport, N: tt_isa::noc::NocId>(
    d: &mut tt_device::Device<T>,
    w: &tt_device::Window,
    tile: tt_isa::noc::NocCoord<N>,
    code: u32,
) -> Result<(), tt_device::TransportError> {
    assert_ne!(code, 0, "an abort carries a code");
    d.write32(w, tile, tt_isa::dataflow::ABORT, code)
}

#[cfg(test)]
mod tests;
