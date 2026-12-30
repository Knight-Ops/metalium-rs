//! What a device can do for the backend: the parts of an [`Engine`].
//!
//! Each part is a trait of ops that belong together, and each op has a default: a refusal by name,
//! nothing to do, or the op composed of others. An engine takes the parts it computes and leaves
//! the others at their defaults ([`engine_defaults`](crate::engine_defaults)), so an op an engine
//! does not have is refused, never run some other way.
//!
//! [`SessionBacked`] is what the engines whose tensors live in one session share: every op of eight
//! parts, written once.

mod attention;
mod buffers;
mod caches;
mod capture;
mod eltwise;
mod info;
mod matmul;
mod moe;
mod placement;
mod probe;
mod profile;
mod reduce;
mod replay;
mod rounded;
mod row_writes;
mod rows;
mod session_backed;
mod staged;
mod state;
mod top_k;

pub use attention::AttentionOps;
pub use buffers::BufferOps;
pub use caches::CacheOps;
pub use capture::CaptureOps;
pub use eltwise::EltwiseOps;
pub use info::EngineInfo;
pub use matmul::MatmulOps;
pub use moe::MoeOps;
pub use placement::PlacementOps;
pub use probe::ProbeOps;
pub use profile::ProfileOps;
pub use reduce::ReduceOps;
pub use replay::ReplayOps;
pub use rounded::RoundedOps;
pub use row_writes::RowWriteOps;
pub use rows::RowOps;
pub use session_backed::SessionBacked;
pub use staged::StagedOps;
pub use state::StateOps;
pub use top_k::TopKOps;

/// What a device can do for the backend, on its server thread: every part together.
pub trait Engine:
    EngineInfo
    + StagedOps
    + BufferOps
    + PlacementOps
    + MatmulOps
    + AttentionOps
    + CacheOps
    + RowOps
    + RowWriteOps
    + ReduceOps
    + TopKOps
    + MoeOps
    + EltwiseOps
    + RoundedOps
    + CaptureOps
    + ReplayOps
    + StateOps
    + ProfileOps
    + ProbeOps
{
}

impl<E> Engine for E where
    E: EngineInfo
        + StagedOps
        + BufferOps
        + PlacementOps
        + MatmulOps
        + AttentionOps
        + CacheOps
        + RowOps
        + RowWriteOps
        + ReduceOps
        + TopKOps
        + MoeOps
        + EltwiseOps
        + RoundedOps
        + CaptureOps
        + ReplayOps
        + StateOps
        + ProfileOps
        + ProbeOps
{
}

/// Gives an engine the named parts of [`Engine`] with every op at its default, which refuses it,
/// does nothing, or composes it of the engine's other ops; with no part named, every part but
/// [`StagedOps`], whose product has no default.
///
/// ```
/// use burn_tt::engine::{Engine, StagedOps};
/// use burn_tt::TtError;
///
/// /// Multiplies in host memory, and keeps no tensors.
/// struct Host;
///
/// impl StagedOps for Host {
///     fn matmul(&mut self, a: &[f32], b: &[f32], [m, k, n]: [usize; 3]) -> Result<Vec<f32>,
///     TtError> {
///         let at = |i, j| (0..k).map(|x| a[i * k + x] * b[x * n + j]).sum();
///         Ok((0..m * n).map(|x| at(x / n, x % n)).collect())
///     }
/// }
/// burn_tt::engine_defaults!(Host);
///
/// fn serves(_: &mut dyn Engine) {}
/// serves(&mut Host);
/// ```
#[macro_export]
macro_rules! engine_defaults {
    ($engine:ty) => {
        $crate::engine_defaults!($engine:
            EngineInfo, BufferOps, PlacementOps, MatmulOps, AttentionOps, CacheOps, RowOps,
            RowWriteOps, ReduceOps, TopKOps, MoeOps, EltwiseOps, RoundedOps, CaptureOps,
            ReplayOps, StateOps, ProfileOps, ProbeOps
        );
    };
    ($engine:ty: $($part:ident),+ $(,)?) => {
        $(impl $crate::engine::$part for $engine {})+
    };
}
