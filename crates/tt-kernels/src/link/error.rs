//! Why an operation on a link failed.

use tt_device::TransportError;
use tt_isa::eth::mover;

use super::ring::RingState;

#[cfg(doc)]
use super::Mover;

/// Why a link operation did not complete.
#[derive(Debug, thiserror::Error)]
pub enum LinkError {
    #[error("{0}")]
    Transport(#[from] TransportError),
    /// The two chips name no cabled pair of tiles, or not the one asked for.
    #[error("no link: {0}")]
    NoLink(&'static str),
    /// A request the mover would refuse, refused here first.
    #[error("refused: {0}")]
    Invalid(&'static str),
    /// The mover reported [`mover::ERROR`].
    #[error("the E1 mover gave up with code {code} ({})", mover::error::name(*code))]
    Mover { code: u32 },
    /// No acknowledgement within the deadline. The link may have dropped.
    #[error("transfer {seq} was not acknowledged (last acknowledged: {acked})")]
    TimedOut { seq: u32, acked: u32 },
    /// E1 did not reach its prologue.
    #[error("E1 did not start")]
    NotStarted,
    /// A ring did not write out the pages waited for within the deadline:
    /// both ends' counts, the sender's first ([`Mover::wait_ring`]). A
    /// doorbell short of the page (`ready`) is a credit never given.
    #[error(
        "the ring did not write out {want} pages: {} (sender {sender:?}, receiver {receiver:?})",
        stalled(sender, *want)
    )]
    RingStalled {
        want: u32,
        sender: RingState,
        receiver: RingState,
    },
}

/// Why a ring's pages up to `want` did not move, by its sender's counts.
fn stalled(sender: &RingState, want: u32) -> &'static str {
    if (sender.ready.wrapping_sub(want) as i32) < 0 {
        "its doorbell was not credited that far"
    } else {
        "the pages did not move"
    }
}

pub type Result<T> = std::result::Result<T, LinkError>;
