//! [`ProbeOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::ProbeOps;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;

impl<T: Transport> ProbeOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        self.mesh.card(0).sync().map_err(TtError::from)?;
        self.mesh
            .card(0)
            .dram_free_bytes_by_channel()
            .ok_or_else(|| TtError::Device("no GDDR attached".into()))
    }
    fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
        let was = self.mesh.card(0).capture_reuse();
        for c in 0..2 {
            self.mesh.card(c).set_capture_reuse(on);
        }
        Ok(was)
    }
    fn set_count_trace_bytes(&mut self, on: bool) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_count_trace_bytes(on);
        }
        Ok(())
    }
    /// Each card plans its own captures (`tt_kernels::mesh::Begin::Planning`): a plan per card, the
    /// tensors the exchanges move kept in GDDR.
    fn set_residency(&mut self, bytes: u64) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_residency(bytes);
        }
        Ok(())
    }
    fn set_l1_region(&mut self, bytes: u64) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_l1_region(bytes);
        }
        Ok(())
    }
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Ok(self.mesh.card(0).probe_captures())
    }
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Ok(self.mesh.card(0).probe_nc_waits()?)
    }
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        let s = self.mesh.card(0);
        Ok((s.restored_bytes(), s.mover_restored_bytes()))
    }
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Ok(self
            .mesh
            .card(0)
            .host_times()
            .stages
            .iter()
            .map(|(stage, t)| {
                (
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.write_calls,
                )
            })
            .collect())
    }
    #[cfg(any(test, feature = "test-probes"))]
    fn probe_exchange_meter(&mut self, on: bool) -> Result<Vec<crate::tp::TraceMeter>, TtError> {
        let was = match on {
            true => self.metered.replace(Default::default()),
            false => self.metered.take(),
        };
        Ok(was
            .unwrap_or_default()
            .into_iter()
            .map(|(trace, (replays, last))| crate::tp::TraceMeter {
                trace,
                replays,
                last,
            })
            .collect())
    }
}
