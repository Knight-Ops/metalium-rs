//! [`CaptureOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::CaptureOps;
use crate::server::BufferId;
use crate::server::EngineTrace;
use crate::tp::{Pending, Placed, TpEngine, BOTH};
use tt_device::Transport;
use tt_kernels::mesh::Begin;
use tt_kernels::session::Session;

impl<T: Transport> CaptureOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn capture_failed(&mut self) -> bool {
        (0..2).any(|c| self.mesh.card(c).capture_failed())
    }
    fn set_op_label(&mut self, label: &'static str) {
        for c in 0..2 {
            self.mesh.card(c).set_op_label(label);
        }
    }
    fn set_op_section(&mut self, section: &'static str) {
        for c in 0..2 {
            self.mesh.card(c).set_op_section(section);
        }
    }
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).clear_unprotected_programs()?;
        }
        Ok(())
    }
    fn clear_scattered_programs(&mut self) -> Result<bool, TtError> {
        let mut any = false;
        for c in 0..2 {
            any |= self.mesh.card(c).clear_scattered_programs()?;
        }
        Ok(any)
    }
    fn set_scratch_sharing(&mut self, on: bool) {
        for c in 0..2 {
            self.mesh.card(c).set_scratch_sharing(on);
        }
    }
    fn keep_past_capture(&mut self, on: bool) {
        for c in 0..2 {
            self.mesh.card(c).keep_past_capture(on);
        }
    }
    fn set_spread_capture(&mut self, on: bool) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_spread_capture(on);
        }
        Ok(())
    }
    fn begin_trace(&mut self) -> Result<(), TtError> {
        self.begin_mesh_trace(Begin::Plain).map(|_| ())
    }
    fn begin_trace_planning(&mut self) -> Result<(), TtError> {
        self.begin_mesh_trace(Begin::Planning).map(|_| ())
    }
    fn begin_trace_planned(&mut self, key: u64) -> Result<bool, TtError> {
        if !self.mesh.has_pending_plan(&BOTH) {
            return Ok(false);
        }
        self.begin_mesh_trace(Begin::Planned(key))
    }
    fn keep_plan_as(&mut self, key: u64, name: &str) -> Result<(), TtError> {
        self.mesh.keep_plan_as(&BOTH, key, name);
        Ok(())
    }
    fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TtError> {
        if !self.mesh.has_plan(&BOTH, key) {
            return Ok(false);
        }
        self.begin_mesh_trace(Begin::Cached(key))
    }
    fn has_pending_plan(&mut self) -> Result<bool, TtError> {
        Ok(self.mesh.has_pending_plan(&BOTH))
    }
    fn end_trace(&mut self) -> Result<EngineTrace, TtError> {
        let k = self
            .capturing
            .ok_or_else(|| TtError::Device("tensor parallelism: no capture is open".into()))?;
        // A row-parallel sum still held is made inside the capture: a replay
        // rewrites its partials, so only a sum the trace makes is this replay's.
        let mut held: Vec<BufferId> = self
            .placed
            .iter()
            .filter(|(_, p)| matches!(p, Placed::Halves(_)))
            .map(|(&id, _)| id)
            .collect();
        held.sort_unstable();
        for id in held {
            self.gather_for(id, "")?;
        }
        // A result left split stays split (a decode step's logits, which its greedy pick reads
        // split): each replay rewrites each card's columns of it, so it is split again after
        // each (`run_generic_trace`) and gathered only when an op reads it whole.
        // Another trace's split result this capture did not read is that trace's, not this one's.
        let left = std::mem::take(&mut self.left_split);
        let split: Vec<(BufferId, Pending)> = self
            .placed
            .iter()
            .filter_map(|(&id, p)| match p {
                Placed::Pending(p) if !left.iter().any(|(l, _)| *l == id) => Some((id, p.clone())),
                _ => None,
            })
            .collect();
        // Those it read, it joined: whole after each of its replays.
        let joins: Vec<(BufferId, [BufferId; 2])> = left
            .iter()
            .filter(
                |(id, p)| matches!(self.placed.get(id), Some(Placed::Rep(ids)) if *ids == p.ids),
            )
            .map(|(id, p)| (*id, p.ids))
            .collect();
        let t = self.mesh.end_trace();
        self.capturing = None;
        let t = t?;
        self.traces.insert(k, t);
        self.split_outputs.insert(k, split);
        self.joins.insert(k, joins);
        Ok(EngineTrace(k))
    }
}
