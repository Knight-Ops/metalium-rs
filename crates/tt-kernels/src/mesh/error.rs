//! Why a mesh operation failed.

use crate::link::LinkError;
use crate::tensor::TensorError;

#[cfg(doc)]
use super::{Mesh, RingTopology, LINK_PROOF_BOUND, STREAM_ABORT};

/// Why a mesh operation failed.
#[derive(Debug, thiserror::Error)]
pub enum MeshError {
    #[error("{0}")]
    Link(#[from] LinkError),
    #[error("card {card}: {error}")]
    Tensor { card: usize, error: TensorError },
    /// A request this mesh refuses (`why`).
    #[error("{0}")]
    Refused(String),
    /// The cards' cables do not join them in the ring asked for: every hop
    /// that has none is named ([`RingTopology`]).
    #[error("no ring: {0}")]
    Topology(String),
    /// A replay whose sender list was streamed ([`Mesh::replay`]) failed while
    /// its cards ran: card `card`'s sender stopped short of its transfers
    /// (`why`). Every card's exchange waits were cancelled ([`STREAM_ABORT`]),
    /// so their syncs report it rather than wait out their deadlines; the
    /// mesh's senders are not usable after it ([`MeshError::Stopped`]).
    #[error("card {card}'s streamed sender list: {why}")]
    Stream { card: usize, why: String },
    /// The mesh's senders stopped (`why`): at a streamed replay that failed
    /// ([`MeshError::Stream`]), or at a replay or an exchange that a card did not issue. An E1 was
    /// left with its doorbell ahead of what it sent, or a ring was never made, so every exchange,
    /// replay and settle is refused at once rather than wait out a deadline. Open a new mesh
    /// ([`Mesh::new`]) to exchange again.
    #[error(
        "the mesh's senders stopped at a failed replay or exchange ({why}): open a \
         new mesh (Mesh::new) to exchange again"
    )]
    Stopped { why: String },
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
    #[error(
        "{}; reset both cards in one call (cargo xtask card-reset); the {} ends: {ends}",
        .failed.join("; "),
        how_many(ends)
    )]
    LinkProof { failed: Vec<String>, ends: String },
    /// Card `card`'s sync failed and an E1 of the mesh had stopped on a record
    /// or an acknowledgement out of sequence rather than take it
    /// (`mover::EthMoverError::RECORD_SEQ`, `ACK_SEQ`): usually card `card`'s own,
    /// which cancelled its exchange waits (`mover::ANOMALY_ABORT` in the abort
    /// word of the unit that faces the neighbour). `why` names the E1, its code and the numbers. The mesh's senders are not usable after it
    /// ([`MeshError::Stopped`]).
    #[error(
        "card {card}'s exchanges were cancelled by its E1 ({why}): open a new mesh \
         (Mesh::new) to exchange again"
    )]
    Anomaly { card: usize, why: String },
}

/// How many `ends` a proof that failed read.
fn how_many(ends: &str) -> String {
    match ends.matches("; ").count() + 1 {
        4 => "four".to_string(),
        n => n.to_string(),
    }
}

pub type Result<T> = std::result::Result<T, MeshError>;

pub(super) fn on(card: usize) -> impl Fn(TensorError) -> MeshError {
    move |error| MeshError::Tensor { card, error }
}
