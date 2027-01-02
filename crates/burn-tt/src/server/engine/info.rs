//! [`EngineInfo`]: what an engine is.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::engine::MatmulOps;
#[cfg(doc)]
use crate::server::{query::supports_batched_layout, Serve};
use crate::MatmulMode;
use tt_kernels::matrix_eltwise::ElementwiseMode;

/// What an engine is, how it computes, and whether it still can.
pub trait EngineInfo {
    /// What the engine can say about the devices when an op first fails (a two-card mesh: both
    /// cards' exchange state, `tt_kernels::mesh::Mesh::diagnose`): read on that failure only,
    /// printed beside it. `None` for a card on its own.
    fn failure_context(&mut self) -> Option<String> {
        None
    }
    /// Before a job of this engine's on a thread that serves other engines too
    /// ([`Serve::serve_together`]): what the thread holds for a session is made this one's
    /// (`Session::claim_thread`).
    fn claim_thread(&mut self) {}
    fn elementwise_mode(&self) -> ElementwiseMode {
        ElementwiseMode::Sfpu
    }
    /// The mesh this engine's card is one of (`crate::mesh_group`): what a
    /// data-parallel exchange over the cards' Ethernet reaches through. `None` for a card on
    /// its own.
    fn mesh_group(&mut self) -> Option<&mut dyn crate::mesh_group::GroupOps> {
        None
    }
    /// Whether the cards can still run anything: an error once they cannot until they are opened
    /// again, which no op's own failure says (a replay's goes to its caller alone).
    fn usable(&mut self) -> Result<(), TtError> {
        Ok(())
    }
    /// How matmuls accumulate on this engine, fixed for its attachment: the
    /// fast FPU path unless the engine was built for exact F32.
    fn matmul_mode(&self) -> MatmulMode {
        MatmulMode::Fast
    }
    /// Can [`MatmulMode::Exact`] run here? The exact path composes element-wise ops and
    /// reductions, which a mesh runs on chip 0 only, so a mesh says no.
    fn supports_exact_matmul(&self) -> bool {
        true
    }
    /// How this engine's transcendentals run (`MathMode`):
    /// `Precise` unless [`EngineInfo::set_math_mode`] (or `TT_MATH=approx` when
    /// its session opened) chose `Approx`.
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        tt_kernels::sfpu::approx::MathMode::Precise
    }
    /// Run the transcendentals in `mode` from the next op on. An engine with
    /// no device-resident element-wise ops refuses, rather than ignoring it.
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        Err(TtError::unsupported(format!(
            "this engine has no math modes (asked for {mode:?})"
        )))
    }
    /// Can this engine keep tensors on the device? If not, every
    /// tensor stays on the host; native `matmul` and `full_reduce` may stage
    /// through L1 if the engine implements them.
    fn supports_dram(&self) -> bool {
        false
    }
    /// Has it the ops that read their number from a tensor (`ReplayOps::eltwise_with_number`), and are they bit
    /// for bit those with the number built in?
    fn reads_numbers(&self) -> bool {
        false
    }
    /// How many cards this engine computes on as one device: 1, or 2 for a tensor-parallel
    /// engine (`crate::tp::TpEngine`).
    fn cards(&self) -> usize {
        1
    }
    /// Does [`MatmulOps::matmul_dram_batched_layout`] work here? Asked once an
    /// attachment ([`supports_batched_layout`]).
    fn supports_batched_layout(&self) -> bool {
        false
    }
    /// How many units an op may have whose units read and write each other's L1
    /// (`Session::linked_units`); 0 where the engine does not run such ops. Asked once an attachment.
    fn linked_units(&self) -> usize {
        0
    }
    /// Everything the engine's device has moved across its transport so far
    /// (`tt_device::Device::traffic`): tensors, descriptors, programs and
    /// polls alike. `None` if the engine has no single device to ask.
    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        None
    }
    fn mesh_execution(&mut self) -> Option<tt_kernels::shard::FabricExecution> {
        None
    }
}
