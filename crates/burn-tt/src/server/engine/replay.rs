//! [`ReplayOps`]: replaying traces.

use crate::error::TtError;
use crate::server::{
    no_traces, BufferId, EngineTrace, GenericTraceRun, InputPayload, OutputKind, TraceRun,
};

/// Replaying a captured trace, and what one is made of.
pub trait ReplayOps {
    /// Overwrite `input`'s values, replay `trace`, and read `output` back:
    /// one round trip.
    fn run_trace(
        &mut self,
        _trace: EngineTrace,
        _input: BufferId,
        _values: &[f32],
        _output: BufferId,
    ) -> Result<TraceRun, TtError> {
        Err(no_traces())
    }
    /// Give a trace back.
    fn release_trace(&mut self, _trace: EngineTrace) {}
    /// The ops `trace` captured, in order, each with its label and its share of
    /// every unit's stream (`tt_kernels::trace::OpRecord`).
    fn trace_ops(
        &mut self,
        _trace: EngineTrace,
    ) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        Err(no_traces())
    }
    /// The number `trace` has in its session's startup records (`tt_kernels::trace::TraceId::raw`,
    /// the `trace` of a `startup::TraceRecord`), on an engine of one session.
    fn trace_record_id(&mut self, _trace: EngineTrace) -> Result<u64, TtError> {
        Err(no_traces())
    }
    /// Name `trace` for the profile mode's report.
    fn set_trace_name(&mut self, _trace: EngineTrace, _name: String) {}
    /// What `trace` costs each unit: its stream's GDDR bytes and the program-cache bytes it
    /// holds, beside what every trace on the unit holds (`Session::trace_footprint`).
    fn trace_footprint(
        &mut self,
        _trace: EngineTrace,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        Err(no_traces())
    }
    /// Overwrite multiple inputs, replay `trace`, and read multiple outputs back.
    fn run_generic_trace(
        &mut self,
        _trace: EngineTrace,
        _inputs: &[(BufferId, InputPayload)],
        _outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        Err(no_traces())
    }
}
