//! [`RowOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::RowOps;
use crate::server::BufferId;
use crate::tp::TpEngine;
use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::tensor::BlockMove;

impl<T: Transport> RowOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("slice", |bf, _, m| bf.slice_rows(m.id(a)?, first, rows))
    }
    fn copy_blocks(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("copy", |bf, s, m| bf.copy_blocks(s, m.id(a)?, moves, dims));
        }
        if let Some(r) = self.split_copy(a, moves, dims)? {
            return Ok(r);
        }
        self.rep_op("copy", |bf, s, m| bf.copy_blocks(s, m.id(a)?, moves, dims))
    }
    fn repack(
        &mut self,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("repack", |bf, s, m| bf.repack(s, m.id(a)?, sources, dims));
        }
        self.rep_op("repack", |bf, s, m| bf.repack(s, m.id(a)?, sources, dims))
    }
    fn gather_indexed(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_indexed(s, m.id(input)?, m.id(indices)?)
        })
    }
    fn select_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Indices local to each card (grouped pages, each card's own experts' tokens): each
        // card's rows of the table, a result local to each card.
        if self.any_local(&[Some(table), Some(indices)]) {
            return self.local_op("select", |bf, s, m| {
                bf.select_rows(s, m.id(table)?, m.id(indices)?, block)
            });
        }
        self.rep_op("select", |bf, s, m| {
            bf.select_rows(s, m.id(table)?, m.id(indices)?, block)
        })
    }
    fn select_tile_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select", |bf, s, m| {
            bf.select_tile_rows(s, m.id(table)?, m.id(indices)?)
        })
    }
    fn select_taps(
        &mut self,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select", |bf, s, m| {
            bf.select_taps(s, m.id(table)?, m.id(indices)?, zero_row)
        })
    }
    fn repack_many(
        &mut self,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&inputs.iter().copied().map(Some).collect::<Vec<_>>()) {
            return self.local_op("repack", |bf, s, m| {
                bf.repack_many(s, &m.ids(inputs)?, sources, dims)
            });
        }
        self.rep_op("repack", |bf, s, m| {
            bf.repack_many(s, &m.ids(inputs)?, sources, dims)
        })
    }
    fn fold_row(
        &mut self,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("fold_row", |bf, s, m| bf.fold_row(s, m.id(a)?, dims, fill));
        }
        self.rep_op("fold_row", |bf, s, m| bf.fold_row(s, m.id(a)?, dims, fill))
    }
    fn spread_cols(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("spread_cols", |bf, s, m| bf.spread_cols(s, m.id(a)?));
        }
        self.rep_op("spread_cols", |bf, s, m| bf.spread_cols(s, m.id(a)?))
    }
    fn split_row(
        &mut self,
        a: BufferId,
        split: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("split_row", |bf, s, m| bf.split_row(s, m.id(a)?, split));
        }
        self.rep_op("split_row", |bf, s, m| bf.split_row(s, m.id(a)?, split))
    }
    fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("read_view", |bf, _, m| {
                bf.read_view(m.id(a)?, first_col, rows, cols)
            });
        }
        self.rep_op("read_view", |bf, _, m| {
            bf.read_view(m.id(a)?, first_col, rows, cols)
        })
    }
    fn gather_rows(
        &mut self,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_rows(s, &m.ids(sources)?, rows, cols)
        })
    }
    fn pick_columns(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pick", |bf, s, m| {
            bf.pick_columns(s, m.id(input)?, m.id(indices)?)
        })
    }
}
