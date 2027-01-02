//! [`RowOps`]: rows and blocks read into new buffers.

use crate::error::TtError;
use crate::server::{unsupported, BufferId, SessionBacked};
use tt_kernels::tensor::BlockMove;

/// Rows and blocks of resident buffers read into new ones.
pub trait RowOps {
    /// Bit-preserving native repack from source coordinates in output order.
    fn repack(
        &mut self,
        _a: BufferId,
        _sources: &[[usize; 2]],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A new `dims` buffer assembled from blocks of `a`
    /// (`Session::copy_blocks`).
    fn copy_blocks(
        &mut self,
        _a: BufferId,
        _moves: &[BlockMove],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    fn gather_indexed(
        &mut self,
        _input: BufferId,
        _indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of `table`, `block` of them an index
    /// (`tt_kernels::session::Session::select_row_blocks`).
    fn select_rows(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of `table`'s tiles seen as one column of them (`tt_kernels::tensor::DramTensor::tile_column`).
    fn select_tile_rows(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of `table` for each of the `[taps, n]` resident indices' taps, side
    /// by side (`Session::select_taps`): an im2col with no host address.
    fn select_taps(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    fn repack_many(
        &mut self,
        _inputs: &[BufferId],
        _sources: &[(usize, [usize; 2])],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A `[1, n]` 32-bit row folded into `dims`, the tail `fill`'s bits
    /// (`Session::fold_row`).
    fn fold_row(
        &mut self,
        _a: BufferId,
        _dims: [usize; 2],
        _fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A `[rows, k]` 32-bit buffer laid out as a column-block operand
    /// (`Session::spread_cols`).
    fn spread_cols(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// One row's runs of `a` as the rows of a new buffer (`Session::split_row`): a head split,
    /// spread over the source tiles.
    fn split_row(
        &mut self,
        _a: BufferId,
        _s: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `[rows, cols]` of the one-tile-row buffer `a` from column `first_col`, a view to be read
    /// (`DramTensor::read_view`): no copy. The caller keeps `a` alive while the view is.
    fn read_view(
        &mut self,
        _a: BufferId,
        _first_col: usize,
        _rows: usize,
        _cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of `sources` gathered into a new buffer
    /// (`Session::gather_rows`): rows a list the host built names (a matmul's
    /// output, a broadcast, a pooling window). A lookup by indices the card
    /// holds, an embedding's, is [`RowOps::select_rows`].
    fn gather_rows(
        &mut self,
        _sources: &[BufferId],
        _rows: &[(usize, usize)],
        _cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `input[r, indices[r]]` for each row, `[rows, 1]`, the indices resident `[rows, 1]` I32
    /// (`Session::pick_columns`).
    fn pick_columns(
        &mut self,
        _input: BufferId,
        _indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows `[first, first + rows)` of `a` as a view: no copy. The caller
    /// keeps `a` alive while the view is.
    fn slice_rows(
        &mut self,
        _a: BufferId,
        _first: usize,
        _rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}

impl<E: SessionBacked> RowOps for E {
    fn repack(
        &mut self,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.repack(session, a, sources, dims)
    }
    fn copy_blocks(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.copy_blocks(session, a, moves, dims)
    }
    fn gather_indexed(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.gather_indexed(session, input, indices)
    }
    fn select_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.select_rows(session, table, indices, block)
    }
    fn select_tile_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.select_tile_rows(session, table, indices)
    }
    fn select_taps(
        &mut self,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.select_taps(session, table, indices, zero_row)
    }
    fn repack_many(
        &mut self,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.repack_many(session, inputs, sources, dims)
    }
    fn fold_row(
        &mut self,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.fold_row(session, a, dims, fill)
    }
    fn spread_cols(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.spread_cols(session, a)
    }
    fn split_row(
        &mut self,
        a: BufferId,
        s: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.split_row(session, a, s)
    }
    fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, _) = self.resident();
        bufs.read_view(a, first_col, rows, cols)
    }
    fn gather_rows(
        &mut self,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.gather_rows(session, sources, rows, cols)
    }
    fn pick_columns(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, session) = self.resident();
        bufs.pick_columns(session, input, indices)
    }
    fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (bufs, _) = self.resident();
        bufs.slice_rows(a, first, rows)
    }
}
