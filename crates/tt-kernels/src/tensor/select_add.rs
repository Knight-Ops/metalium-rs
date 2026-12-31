//! Rows added into a tensor at the rows an index names.

use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::l1::SLOT_BYTES;

use super::eltwise::eltwise_rows;
use super::error::{Result, TensorError};
use super::programs::{placed_run, RowsOp, RunSlots};
use super::work::{Job, Step};
use super::{DramTensor, Elem};
use crate::job::{read_part, slot};
use crate::l1::DATA_BASE;

/// `out`'s rows plus `values`' rows at the rows `indices` name, in index order, written over
/// `out` in place: Burn's `select_add` along rows (an embedding's gradient), the indices resident
/// (`[n, 1]` I32) and never read by the host. One job a group of `out`'s tile columns (no two
/// jobs touch one byte), and in it one block an index: the index's tile read, `SELECT_ROWS` of
/// `out`'s row `indices[j]` and of `values`' row `j` (`positions`, `[n, 1]` I32, holds `j`), an
/// `ADD` of the two (`kind::ADD`, the row's tiles), and `SCATTER_ROWS` of the sum back to row
/// `indices[j]`. Both records' slots are unknown to the region's footprint check, so each
/// block's gather waits for the block before to be written out and released
/// (`RELEASED`, `Release::Written`) and a row repeated reads the sum the last one wrote: each row's
/// additions are made in index order, bit for bit Flex's loop. An index outside `out`'s rows is
/// the select's `DOMAIN`.
pub(crate) fn select_add_rows_jobs(
    out: &DramTensor,
    indices: &DramTensor,
    positions: &DramTensor,
    values: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    use crate::sfpu::kernel::Formats;
    let n = indices.rows;
    out.expect("a select-add's table", Elem::F32)?;
    values.expect("a select-add's values", Elem::F32)?;
    indices.expect("a select-add's indices", Elem::I32)?;
    positions.expect("a select-add's positions", Elem::I32)?;
    if n == 0
        || indices.cols != 1
        || (positions.rows, positions.cols) != (n, 1)
        || (values.rows, values.cols) != (n, out.cols)
        || out.rows == 0
        || out.rows > i32::MAX as usize
        || !out.placement.owned()
    {
        return Err(TensorError::Shape(format!(
            "a select-add of [{n}, {}] indices and [{}, {}] values into an owned [{}, {}] table",
            indices.cols, values.rows, values.cols, out.rows, out.cols
        )));
    }
    let ct = out.grid()[1];
    // A block's slots: the index and position tiles, then a group's columns of `out`'s row,
    // `values`' row and their sum.
    let room = ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(2) / 3;
    let width = ct
        .div_ceil(units.max(1))
        .clamp(1, room.min(SELECT_ADD_TILES));
    let [idx_at, pos_at, a_at, b_at, o_at, end] =
        [0, 1, 2, 2 + width, 2 + 2 * width, 2 + 3 * width].map(|n| slot(DATA_BASE, n));
    if u64::from(end) > tt_isa::l1::DATA.end {
        return Err(TensorError::Shape(
            "a select-add's slots are outside the data arena".into(),
        ));
    }
    crate::l1::note_planned_top(end.into());
    let add = RowsOp {
        rows: eltwise_rows(crate::kind::ADD, 1),
        ..RowsOp::whole(crate::kind::ADD)
    };
    let (out_ref, values_ref) = (out.tensor_ref().encode(), values.tensor_ref().encode());
    let read_tile = |tile, at: u32, port| read_part(tile, 0..SLOT_BYTES, port, at);
    let mut jobs = Vec::new();
    for g in 0..ct.div_ceil(width) {
        let (j0, j1) = (g * width, ((g + 1) * width).min(ct));
        let cols = j1 - j0;
        let slots = RunSlots::unary(cols, a_at, o_at).by(b_at);
        let sum = placed_run(add, slots, Formats::FP32)?;
        let mut job = Vec::new();
        for j in 0..n {
            // Index `j` is row `q` of its tile: the records read it at `(0, 0)` of the slot that
            // row starts.
            let q = (j % 32) as u32;
            let row = (q / 16 * 512 + q % 16 * 16) * 4;
            let mut gather = vec![
                read_tile(indices.tile(j / 32, 0), idx_at, 0),
                read_tile(positions.tile(j / 32, 0), pos_at, 1),
                record::SelectRows {
                    idx_at: idx_at + row,
                    count: 1,
                    bound: out.rows as u32,
                    j0: j0 as u32,
                    cols: cols as u32,
                    stage_at: a_at,
                    word: record::SelectRowsWord::default(),
                }
                .encode(),
            ];
            gather.extend(out_ref);
            gather.push(
                record::SelectRows {
                    idx_at: pos_at + row,
                    count: 1,
                    bound: n as u32,
                    j0: j0 as u32,
                    cols: cols as u32,
                    stage_at: b_at,
                    word: record::SelectRowsWord::default(),
                }
                .encode(),
            );
            gather.extend(values_ref);
            let mut scatter = vec![record::ScatterRows {
                idx_at: idx_at + row,
                count: 1,
                bound: out.rows as u32,
                j0: j0 as u32,
                cols: cols as u32,
                stage_at: o_at,
                word: record::ScatterRowsWord::default(),
            }
            .encode()];
            scatter.extend(out_ref);
            job.extend([
                Step::list("select-add gather", gather),
                sum.clone(),
                Step::list("select-add scatter", scatter),
            ]);
        }
        jobs.push(job);
    }
    Ok(jobs)
}

/// The most tile columns one [`select_add_rows_jobs`] job takes: as a row select's group.
const SELECT_ADD_TILES: usize = 24;
