//! [`RowWriteOps`] over the two cards.

use crate::error::TtError;
use crate::server::engine::RowWriteOps;
use crate::server::{BlockArg, BufferId};
use crate::tp::{Pending, Placed, TpEngine};
use tt_device::Transport;
use tt_kernels::index::Repeats;
use tt_kernels::session::Session;
use tt_kernels::tensor::BlockOperand;

impl<T: Transport> RowWriteOps for TpEngine<T>
where
    Session<T>: Send,
{
    fn rows_add(
        &mut self,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rows_add", |bf, s, m| {
            bf.rows_add(s, m.id(t)?, indices, m.id(value)?)
        })
    }
    fn select_add_rows(
        &mut self,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select_add", |bf, s, m| {
            bf.select_add_rows(s, m.id(t)?, m.id(indices)?, m.id(value)?)
        })
    }
    fn assign_rows(
        &mut self,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("assign", |bf, s, m| {
            bf.assign_rows(s, m.id(t)?, m.id(value)?, rows)
        })
    }
    fn scatter_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(parts) = self.one_part(table) {
            let whole = match self.placed.get(&values) {
                Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => {
                    let t = self.bufs[0].operand(ids[0])?;
                    [t.rows, t.cols]
                }
                _ => {
                    let ids = self.rep_ids_mapped(values, "scatter")?;
                    let t = self.bufs[0].operand(ids[0])?;
                    [t.rows, t.cols]
                }
            };
            let block = BlockArg {
                id: values,
                at: [0, 0],
                dims: whole,
            };
            let made = self.write_heads(table, parts, indices, block, column, None)?;
            return Ok(made.expect("a copy"));
        }
        self.rep_op("scatter", |bf, s, m| {
            bf.scatter_rows(s, m.id(table)?, m.id(indices)?, m.id(values)?, column)
        })
    }
    fn scatter_rows_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
        repeats: Repeats,
    ) -> Result<(), TtError> {
        if let Some(parts) = self.one_part(table) {
            self.write_heads(table, parts, indices, values, column, Some(repeats))?;
            return Ok(());
        }
        self.each("scatter", |bf, s, m| {
            let values = m.blk(values)?;
            bf.scatter_rows_into(s, m.id(table)?, m.id(indices)?, values, column, repeats)
        })?;
        Ok(())
    }
    fn scatter_row_segments_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        // A state placed by heads: each card its part's segments (whole ones), from values held
        // whole on both cards.
        if let Some(parts) = self.one_part(table) {
            let what = "a segment write of a state placed by heads";
            let [g, width] = values.dims;
            let idx = self.rep_ids_mapped(indices, what)?;
            let ids = self.rep_ids_mapped(values.id, what)?;
            for (c, p) in parts.iter().enumerate() {
                if width == 0
                    || p.col0 % width != 0
                    || p.cols % width != 0
                    || p.col0 + p.cols > g * width
                {
                    return Err(TtError::unsupported(format!(
                        "tensor parallelism: a part of columns {}..{} is not whole segments of {width}",
                        p.col0,
                        p.col0 + p.cols
                    )));
                }
                if p.cols == 0 {
                    continue;
                }
                let tv = self.bufs[c].operand(ids[c])?;
                let ti = self.bufs[c].get(idx[c])?.clone();
                let part = self.bufs[c].operand(p.id)?;
                let block = BlockOperand {
                    tensor: &tv,
                    at: [values.at[0] + p.col0 / width, values.at[1]],
                    dims: [p.cols / width, width],
                };
                self.mesh
                    .card(c)
                    .scatter_row_segments_into(&part, &ti, block)
                    .map_err(TtError::from)?;
            }
            return Ok(());
        }
        self.each("scatter", |bf, s, m| {
            bf.scatter_row_segments_into(s, m.id(table)?, m.id(indices)?, m.blk(values)?)
        })?;
        Ok(())
    }
    fn write_row_runs(
        &mut self,
        table: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        // A replicated state only (a short convolution's): each card writes its own copy. One
        // placed in parts is refused before anything runs, and its caller composes.
        if !matches!(self.placed.get(&table), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: row runs written into a state that is not replicated",
            ));
        }
        self.each("row runs", |bf, s, m| {
            bf.write_row_runs(s, m.id(table)?, m.id(src)?, runs)
        })?;
        Ok(())
    }
}
