//! [`ProbeOps`]: settings and meters for gates.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::engine::ReplayOps;
use crate::server::no_traces;

/// Settings and meters for gates and diagnoses: never set by a shipped path.
pub trait ProbeOps {
    /// Plan every capture from here on for L1 residency, in a region of `bytes` a unit (0: off;
    /// `Session::set_residency`).
    #[doc(hidden)]
    fn set_residency(&mut self, _bytes: u64) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// How many captures the session has begun (`Session::probe_captures`).
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Err(no_traces())
    }
    /// Every unit's NC waits since last taken, zeroed (`Session::probe_nc_waits`).
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Err(no_traces())
    }
    /// Program bytes replays have put back in the units' caches: the host's
    /// (`Session::restored_bytes`) and the B movers' (`Session::mover_restored_bytes`).
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        Err(no_traces())
    }
    /// What every unit's program cache recorded since the last call, then logging on or off.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_program_log(
        &mut self,
        _on: bool,
    ) -> Result<Vec<Vec<tt_kernels::program_cache::Event>>, TtError> {
        Err(no_traces())
    }
    /// The tensor-parallel exchange meter (`crate::tp::probe_exchange_meter`).
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_exchange_meter(&mut self, _on: bool) -> Result<Vec<crate::tp::TraceMeter>, TtError> {
        Err(TtError::unsupported(
            "the exchange meter is a tensor-parallel device's (`TT_TOPOLOGY=tp:<a>,<b>`)",
        ))
    }
    /// GDDR bytes free on the fullest channel and in all (`Session::dram_free_bytes_by_channel`).
    #[doc(hidden)]
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        Err(no_traces())
    }
    /// The session's host stages so far (`Session::host_times`): each stage's name, its time
    /// in ms, its count and its write calls. A diagnosis's snapshot.
    #[doc(hidden)]
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Err(no_traces())
    }
    /// Count what each op of every trace captured from here on moves through GDDR
    /// (`Session::set_count_trace_bytes`), read back with [`ReplayOps::trace_ops`].
    #[doc(hidden)]
    fn set_count_trace_bytes(&mut self, _on: bool) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// Let the traces captured from here on reuse their own tensors' GDDR
    /// (`Session::set_capture_reuse`); the previous setting.
    #[doc(hidden)]
    fn set_capture_reuse(&mut self, _on: bool) -> Result<bool, TtError> {
        Err(no_traces())
    }
    /// Keep `bytes` at the top of each unit's L1 arena for a persistent region in every trace
    /// captured from here on (`Session::set_l1_region`).
    #[doc(hidden)]
    fn set_l1_region(&mut self, _bytes: u64) -> Result<(), TtError> {
        Err(no_traces())
    }
}
