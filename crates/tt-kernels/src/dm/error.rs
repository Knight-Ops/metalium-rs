//! Why a mover's operation failed.

use tt_device::TransportError;
use tt_isa::dm::{self, MoverError};

use super::WriteNoc;

#[cfg(doc)]
use super::DataMover;

/// Why a data-mover operation did not complete.
#[derive(Debug, thiserror::Error)]
pub enum DmError {
    #[error("{0}")]
    Transport(#[from] TransportError),
    /// A descriptor the mover would refuse, refused here first, as it would be.
    #[error("descriptor refused before submission ({0})")]
    Invalid(MoverError),
    /// The mover refused the descriptor with this code.
    #[error("the data mover refused the descriptor (code {0}, {name})", name = dm::error::name(*.0))]
    Mover(u32),
    /// Not finished within the deadline. `stuck`: what the list it waited on held and the tile's
    /// credit words, read on the time-out path only ([`DataMover::stuck_list`]); empty where it
    /// was not read.
    #[error(
        "descriptor {seq} did not finish (last finished: {done}){}",
        what_stuck(stuck)
    )]
    TimedOut { seq: u32, done: u32, stuck: String },
    /// B did not reach its prologue.
    #[error("RISCV B did not start the data mover")]
    NotStarted,
    /// The write NoC asked for is one this mover's image does not have: only
    /// NC writes on NoC #1 (`tt_isa::dm::write_noc`); B writes on NoC #0.
    #[error("{:?} writes on NoC #0 only; {noc:?} is NC's", .mover.core)]
    WriteNoc { mover: dm::Mover, noc: WriteNoc },
    /// Queued list `list` failed with this code (`tt_isa::dm::QUEUE_ERROR`);
    /// the queue has stopped.
    #[error(
        "queued list {list} failed (code {code}, {}); the queue has stopped{}",
        dm::error::name(*code),
        unnamed(*list)
    )]
    Queued { list: u32, code: u32 },
    /// The mover's list ring (`ring` entries, `tt_isa::dm::LIST_MAX`, and its
    /// `tt_isa::dm::QUEUE_LEN` slots) has no room for `need` more entries
    /// unless list `held` finishes first, and `held` waits for the host
    /// ([`DataMover::enqueue_held`]: a gate the host opens after queueing):
    /// waiting would never end. Queue less, or open the gate
    /// ([`DataMover::release_held`]) first.
    #[error(
        "the mover's {ring}-entry list ring has no room for {need} more entries until \
         list {held} finishes, and list {held} waits for the host (a gate not yet \
         opened): queue less, or open the gate first"
    )]
    RingFull { need: u32, ring: u32, held: u32 },
    /// List `seq` made no progress (last finished: `done`) while another unit's queue had
    /// stopped on a refusal ([`DataMover::drain_watching`]): this unit waits, at a barrier, for a
    /// unit that will never arrive. The refusal is the other unit's to report.
    #[error(
        "descriptor {seq} waits (last finished: {done}) behind another unit's queue, \
         stopped on a refusal"
    )]
    PeerRefused { seq: u32, done: u32 },
    /// The mover's own words (`[SEQ, DONE, ERROR, QUEUE_HEAD, QUEUE_DONE, QUEUE_ERROR,
    /// QUEUE_ERROR_AT]`) were not all zero once its image ran, though the host zeroed them with
    /// the core held ([`DataMover::start_on`]): something else wrote them.
    #[error(
        "the data mover's words [seq done error queue_head queue_done queue_error \
         queue_error_at] were {words:x?} once it started, after the host zeroed them"
    )]
    Unsettled { words: [u32; 7] },
}

/// What a wait that timed out read of the list it waited on, if anything.
fn what_stuck(stuck: &str) -> String {
    if stuck.is_empty() {
        String::new()
    } else {
        format!("; {stuck}")
    }
}

/// The mover's own refusal names the list, from 1.
fn unnamed(list: u32) -> &'static str {
    if list == 0 {
        " (no failed list: an error word the mover did not write)"
    } else {
        ""
    }
}

pub type Result<T> = std::result::Result<T, DmError>;
