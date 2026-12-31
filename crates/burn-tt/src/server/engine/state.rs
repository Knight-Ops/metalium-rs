//! [`StateOps`]: state kept across replays.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::DramBuffers;
use crate::server::{no_traces, unsupported, BufferId, EngineSnapshot, RowGroup};

/// State that outlives a replay: copied on the device, to the host, and to a trace snapshot.
pub trait StateOps {
    /// The state a trace snapshot is good for, before a build ([`DramBuffers::snapshot_state`]).
    fn snapshot_state(&mut self) -> Result<Vec<u8>, TtError> {
        Err(no_traces())
    }
    /// What was made since it was `start` ([`DramBuffers::take_snapshot`]).
    fn take_snapshot(&mut self, _start: &[u8]) -> Result<EngineSnapshot, TtError> {
        Err(no_traces())
    }
    /// Be the engine a snapshot was taken of ([`DramBuffers::read_snapshot`],
    /// [`DramBuffers::put_read`]).
    fn put_snapshot(
        &mut self,
        _start: &[u8],
        _state: &[u8],
        _contents: &[u8],
    ) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// Copy `src` into `dst` on the device without allocating a new buffer.
    fn copy_into(&mut self, _src: BufferId, _dst: BufferId) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// [`StateOps::copy_into`] of each `(source, destination)`, no destination another tensor of
    /// the call: in one op where the engine has one.
    fn copy_all_into(&mut self, pairs: &[(BufferId, BufferId)]) -> Result<(), TtError> {
        pairs.iter().try_for_each(|&(s, d)| self.copy_into(s, d))
    }
    /// Each group's rows `(buffer, first, rows)`, as their tiles lie ([`crate::rows_to_host`]).
    fn rows_to_host(&mut self, _groups: &[RowGroup]) -> Result<Vec<Vec<u8>>, TtError> {
        Err(unsupported())
    }
    /// [`StateOps::rows_to_host`]'s reverse.
    fn rows_from_host(&mut self, _groups: &[RowGroup], _from: &[&[u8]]) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// `rows_from_host` over tile runs of packed tensors: each group `(buffer, first, tiles)`.
    fn tile_runs_from_host(
        &mut self,
        _groups: &[RowGroup],
        _from: &[&[u8]],
    ) -> Result<(), TtError> {
        Err(unsupported())
    }
}
