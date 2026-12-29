//! [`SessionBacked`]: the engines whose tensors live in one session.

use crate::error::TtError;
use crate::server::DramBuffers;
use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::Session;

/// An engine whose resident tensors live in one session's GDDR: one card's
/// ([`CardEngine`](crate::CardEngine)), or the first of a mesh's
/// ([`MeshEngine`](crate::MeshEngine)).
///
/// Implementing it gives the engine the parts of [`Engine`](super::Engine) that both kinds run the
/// same way, in that session: [`BufferOps`](super::BufferOps), [`CacheOps`](super::CacheOps),
/// [`RowOps`](super::RowOps), [`RowWriteOps`](super::RowWriteOps), [`ReduceOps`](super::ReduceOps),
/// [`TopKOps`](super::TopKOps), [`MoeOps`](super::MoeOps) and [`EltwiseOps`](super::EltwiseOps). An
/// op that one card has and a mesh has not belongs in another part: here, a mesh would run it on
/// its first card without a word.
pub trait SessionBacked {
    type Transport: Transport;
    /// The tensors and the session that holds them; an error on an engine that keeps none.
    fn resident(&mut self) -> Result<(&mut DramBuffers, &mut Session<Self::Transport>), TtError>;
    /// The fidelity of a product that names none.
    fn fidelity(&self) -> Fidelity;
    /// Per-role budget of a run (`tt_kernels::runtime::run`).
    fn budget(&self) -> u64;
}
