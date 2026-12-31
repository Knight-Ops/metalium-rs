//! Traces replayed with their inputs written and outputs read.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::engine::ProfileOps;
use std::sync::Arc;

use crate::server::ids::name;
use crate::server::queue::{run, submit};
use crate::server::{BufferName, EngineTrace, GenericTraceRun, InputPayload, OutputKind};
use crate::tensor::Buffer;
use crate::TtDevice;

/// `values` as numbers for ops to read (`ReplayOps::numbers`), without waiting: their tensor.
pub(crate) fn numbers(device: TtDevice, values: Vec<f32>) -> Arc<Buffer> {
    let [rows, cols] = tt_kernels::tensor::Numbers::dims(values.len());
    let what = || "a step's numbers".to_string();
    let (id, _) = submit("upload", device, [rows, cols], what, move |engine, _| {
        engine.numbers(&values)
    });
    Buffer::owned(device, id, [rows, cols])
}

/// Another name for `buffer`'s GDDR ([`crate::server::Ids::named_again`]), which holds it too. What made `buffer` failing is an
/// error of this.
pub(crate) fn named_again(buffer: &Buffer) -> Result<Arc<Buffer>, TtError> {
    let (device, of) = (buffer.device, buffer.id);
    let dims = [buffer.rows, buffer.cols];
    let id = name(dims);
    let buffer = Buffer::owned(device, id, dims);
    run(device, move |_, ids| ids.named_again(id, of))?;
    Ok(buffer)
}

/// [`run_generic_trace`] with the replay stamped ([`ProfileOps::profile_generic_trace`]).
pub(crate) fn profile_generic_trace(
    device: TtDevice,
    trace: EngineTrace,
    inputs: Vec<(BufferName, InputPayload)>,
    outputs: Vec<(BufferName, OutputKind)>,
) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
    run(device, move |engine, ids| {
        ids.healthy()?;
        engine.profile_generic_trace(trace, &ids.paired(inputs)?, &ids.paired(outputs)?)
    })
}

pub fn run_generic_trace(
    device: TtDevice,
    trace: EngineTrace,
    inputs: Vec<(BufferName, InputPayload)>,
    outputs: Vec<(BufferName, OutputKind)>,
) -> Result<GenericTraceRun, TtError> {
    run(device, move |engine, ids| {
        ids.healthy()?;
        engine.run_generic_trace(trace, &ids.paired(inputs)?, &ids.paired(outputs)?)
    })
}
