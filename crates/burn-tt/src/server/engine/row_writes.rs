//! [`RowWriteOps`]: rows written.

use crate::error::TtError;
use crate::server::{unsupported, BlockArg, BufferId, IndexShape, SessionBacked};
use tt_kernels::index::Repeats;

/// Rows written into a copy of a buffer, or into the buffer itself.
pub trait RowWriteOps {
    /// `t` with `value`'s rows added to the rows `indices` name, in order
    /// (`Session::rows_add`): an embedding's gradient.
    fn rows_add(
        &mut self,
        _t: BufferId,
        _indices: &[usize],
        _value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `t` with `value`'s rows added to the rows the resident `[1, n]` I32 `indices` name, in
    /// order (`Session::select_add_rows`): an embedding's gradient, no index read by the host.
    fn select_add_rows(
        &mut self,
        _t: BufferId,
        _indices: BufferId,
        _value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A copy of `t` with `value`'s row `s` at row `d` for each `(d, s)`
    /// (`Session::assign_rows`): a `slice_assign` of whole rows.
    fn assign_rows(
        &mut self,
        _t: BufferId,
        _value: BufferId,
        _rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A copy of `table` with `values`' row `i` at its row `indices[i]`, the
    /// indices a resident I32 buffer, `[1, n]` or `[n, 1]` as `at` says
    /// (`Session::scatter_rows`): a `scatter_nd` with `Assign` over whole rows.
    fn scatter_rows(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _values: BufferId,
        _at: IndexShape,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`RowWriteOps::scatter_rows`] into `table` itself (`Session::scatter_rows_with`), `repeats`
    /// what it promises of a row named twice.
    fn scatter_rows_into(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _values: BlockArg,
        _at: IndexShape,
        _repeats: Repeats,
    ) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// One row of `table` written in place from `values`, a `[g, S]` block whose rows side by
    /// side are the row, at the one resident index `indices` (`[1, 1]`)
    /// (`Session::scatter_row_segments_into`): a decode step's keys or values, a head a row, into
    /// a position-major cache's row with no repack of them first.
    fn scatter_row_segments_into(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _values: BlockArg,
    ) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// `table`'s rows written in place from `src`'s, a run `(d, s, n)` its rows `d..d + n` from
    /// `src`'s `s..s + n` (`Session::write_row_runs`): a short convolution's state advanced by a
    /// step.
    fn write_row_runs(
        &mut self,
        _table: BufferId,
        _src: BufferId,
        _runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> RowWriteOps for E {
    fn rows_add(
        &mut self,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.rows_add(session, t, indices, value)
    }
    fn select_add_rows(
        &mut self,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.select_add_rows(session, t, indices, value)
    }
    fn assign_rows(
        &mut self,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.assign_rows(session, t, value, rows)
    }
    fn scatter_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        at: IndexShape,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.scatter_rows(session, table, indices, values, at)
    }
    fn scatter_rows_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        at: IndexShape,
        repeats: Repeats,
    ) -> Result<(), TtError> {
        let (bufs, session) = self.resident();
        bufs.scatter_rows_into(session, table, indices, values, at, repeats)
    }
    fn scatter_row_segments_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        let (bufs, session) = self.resident();
        bufs.scatter_row_segments_into(session, table, indices, values)
    }
    fn write_row_runs(
        &mut self,
        table: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        let (bufs, session) = self.resident();
        bufs.write_row_runs(session, table, src, runs)
    }
}
