//! [`CaptureOps`]: capturing traces.

use crate::error::TtError;
use crate::server::no_traces;
use crate::server::EngineTrace;

/// Capturing traces (`tt_kernels::trace`): beginning and ending one, its residency plan, and the
/// program cache it needs.
pub trait CaptureOps {
    /// Whether an op failed inside the open capture, which its end then refuses
    /// (`Session::capture_failed`).
    fn capture_failed(&mut self) -> bool {
        false
    }
    /// Start capturing a trace (`tt_kernels::trace`; [`crate::Trace`]).
    fn begin_trace(&mut self) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// End it: the trace's number.
    fn end_trace(&mut self) -> Result<EngineTrace, TtError> {
        Err(no_traces())
    }
    /// Start capturing a trace that applies the residency plan the last plan pass made, kept
    /// under `key` if it holds (`Session::begin_trace_planned_as`): `false`, starting nothing,
    /// without one.
    fn begin_trace_planned(&mut self, _key: u64) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Keep the residency plan captured under `key` for later processes as `name`, and look for one
    /// there (`Session::keep_plan_as`). Nothing where the engine keeps no plans.
    fn keep_plan_as(&mut self, _key: u64, _name: &str) -> Result<(), TtError> {
        Ok(())
    }
    /// Start capturing a trace that applies the residency plan kept under `key`
    /// (`Session::begin_trace_cached`): `false`, starting nothing, without one.
    fn begin_trace_cached(&mut self, _key: u64) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Whether the last plan pass made a plan for [`CaptureOps::begin_trace_planned`] to apply
    /// (`Session::has_pending_plan`).
    fn has_pending_plan(&mut self) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Evict every unit's programs, those traces hold too, for a capture refused with
    /// [`TtError::ProgramsScattered`] to be taken again (`Session::clear_unprotected_programs`).
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        Err(TtError::unsupported(
            "this engine keeps no program cache to clear",
        ))
    }
    /// The same on the units alone that refused the capture (`Session::clear_scattered_programs`):
    /// `false`, clearing nothing, where the engine does not know them.
    fn clear_scattered_programs(&mut self) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Whether captures begun from now deal their small ops from a hashed start unit, for a
    /// capture refused with [`TtError::ProgramsCrowded`] to be taken again
    /// (`Session::set_spread_capture`).
    fn set_spread_capture(&mut self, _on: bool) -> Result<(), TtError> {
        Err(TtError::unsupported(
            "this engine keeps no program cache to spread",
        ))
    }
    /// Whether captures begun from now that reuse their own GDDR share the live traces' scratch,
    /// for a caller that captures again on [`TtError::Outlived`] (`Session::set_scratch_sharing`).
    /// Nothing where the engine keeps no traces.
    fn set_scratch_sharing(&mut self, _on: bool) {}
    /// While `on`, what is made is kept past the open capture, if there is one
    /// (`Session::keep_past_capture`).
    fn keep_past_capture(&mut self, _on: bool) {}
    /// Start capturing a trace that, with residency on, plans the next and is kept only if it
    /// plans nothing (`Session::begin_trace_planning`: where it makes a plan, its trace is not
    /// stored and can only be released); otherwise [`CaptureOps::begin_trace`].
    fn begin_trace_planning(&mut self) -> Result<(), TtError> {
        self.begin_trace()
    }
    /// Name the device work queued from here on: the Burn op (or part) whose job
    /// runs next, kept in a capture's records (`Session::set_op_label`).
    fn set_op_label(&mut self, _label: &'static str) {}
    /// Name the model code's section of the device work queued from here on
    /// ([`crate::profile::section`]), kept in a capture's records (`Session::set_op_section`).
    fn set_op_section(&mut self, _section: &'static str) {}
}
