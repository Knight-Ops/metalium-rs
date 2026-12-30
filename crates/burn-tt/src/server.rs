//! One server thread per attached device, owning its hardware.
//!
//! Burn requires tensors and devices to be `Send + Sync + 'static` and calls
//! ops from whatever thread it likes. The hardware is neither: a
//! `tt_device::Device` takes `&mut self` for everything, `Device<Kmd>` is not
//! `Sync`, and the simulator is a `!Send` process-wide singleton. So each
//! device's hardware lives on a thread of its own, created by [`attach`], and
//! ops send it jobs and block on the answer. The thread is also where the
//! hardware is *created*: [`attach`] runs the caller's factory there, which is
//! what lets a `!Send` simulator serve at all.
//!
//! Dropping the [`AttachGuard`] closes the job queue, waits for the thread, and
//! so drops the hardware -- which for silicon returns the chip to idle
//! (`tt_device::Device`'s `Drop`). One `Device` per chip applies here as
//! everywhere: attaching a chip twice is refused.

mod args;
mod attachments;
mod buffers;
mod card;
mod client;
mod donation;
pub mod engine;
mod ids;
mod mesh;
pub(crate) mod note;
mod query;
mod queue;
mod serve;

pub use args::{
    one_card_unused, AttentionOperands, Batch, BlockArg, BoundedAttention, BoundedSegment,
    DeltaJobs, Float, GenericTraceRun, GroupedFilter, GroupedMoe, GroupedProduct, HalfCast,
    IndexShape, InputPayload, MatmulArg, NormBlocks, OnlineAttention, OutputKind, OutputPayload,
    PartialsAttention, PartialsOperands, PowArg, Rounding, RoutedProduct, RowGroup, RowsAttention,
    SortedBuffers, TraceRun, Update, Zeros,
};
pub use attachments::{attach, attach_together, AttachGuard};
pub use buffers::{DramBuffers, EngineSnapshot};
pub use card::{CardEngine, KmdEngine, SessionBox, SessionSlot};
pub use donation::copy_into;
pub use engine::{Engine, SessionBacked};
pub use mesh::MeshEngine;
pub use query::{device_traffic, mesh_execution};
pub use serve::Serve;
pub use tt_kernels::tensor::Elem;

pub(crate) use attachments::{
    attach_under, attached_devices, attachment, detach, forget_failures, init,
};
pub(crate) use card::card_engine_with_elementwise;
pub(crate) use client::*;
pub(crate) use donation::{
    copy_all_into, donate, donated_since, is_written_in_place, scatter_row_segments_into,
    scatter_rows_into, undonate, write_blocks_into, write_generation, write_row_runs_into,
    write_state_rows, written_in_place,
};
pub use ids::BufferName;
pub(crate) use ids::Ids;
pub(crate) use ids::{name_buffer, resolved};
pub(crate) use mesh::kmd_mesh_engine;
pub(crate) use query::{
    attachable, cards, elementwise_mode, matmul_mode, numerics, on_a_mesh, supports_batched_layout,
    supports_dram, supports_exact_matmul,
};
pub(crate) use queue::{ask, keep_past_capture, run, run_if_attached, try_run, try_sync, Reply};

use crate::error::TtError;

/// A tensor kept on the device, by the numbering of the [`Engine`] that holds it. Its callers have
/// a [`BufferName`], which `server::Ids` translates.
pub type BufferId = u64;

/// A trace an engine holds, by the engine's own numbering. Not the trace's number in its session,
/// which names its records ([`ReplayOps::trace_record_id`](engine::ReplayOps::trace_record_id)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineTrace(pub u64);

impl EngineTrace {
    /// The trace after this one.
    pub(crate) fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

impl std::fmt::Display for EngineTrace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

fn no_traces() -> TtError {
    TtError::unsupported("this engine does not capture traces")
}

fn unsupported() -> TtError {
    TtError::unsupported("this engine keeps no tensors on the device")
}
