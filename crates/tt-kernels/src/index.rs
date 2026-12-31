//! B copies selected raw datums using checked resident indices; no arithmetic.

use tt_isa::dm::{words, TILE_DATA, TILE_SLOT};

use crate::tensor::{DramTensor, Elem, Job, Placement, Result, Step, TensorError, TransferBatch};

mod dense;
mod pick;
mod scatter;
mod select;
#[cfg(test)]
mod tests;

pub use dense::{
    dense_pays, dense_rows_l1, probe_dense_rows, DenseBuild, DenseRows, DenseRowsProbe,
    DENSE_WIDTH_MAX,
};
pub(crate) use dense::{dense_rows_jobs, select_dense_jobs};
pub(crate) use pick::pick_many_jobs;
pub use pick::{picks_fit, PICK_MANY_MAX};
pub use scatter::Repeats;
pub(crate) use scatter::{
    scatter_batches, scatter_row_segments_jobs, scatter_row_segments_work, scatter_rows_jobs,
    scatter_rows_work, zero_tile_row_jobs,
};
pub use select::select_taps_cols;
pub(crate) use select::{select_rows_jobs, select_taps_jobs};

pub(crate) fn jobs(
    input: &Placement,
    indices: &DramTensor,
    output: &Placement,
    [rows, cols]: [usize; 2],
    bytes: u32,
) -> Result<Vec<Job>> {
    indices.expect("resident gather indices", Elem::I32)?;
    if rows == 0
        || rows > 32
        || cols == 0
        || cols > i32::MAX as usize
        || [indices.rows, indices.cols] != [rows, 1]
    {
        return Err(TensorError::Shape(
            "resident gather needs a bounded row batch and one index per row".into(),
        ));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("resident indices", TILE_SLOT, 64, 0..1);
    let src = req.scratch("indexed source tile", TILE_SLOT, 64, 0..1);
    let dst = req.scratch("indexed output tile", TILE_SLOT, 64, 0..1);
    let zero = req.scratch("indexed output initialization", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, src, dst, zero) = (
        layout.addr(idx),
        layout.addr(src),
        layout.addr(dst),
        layout.addr(zero),
    );
    let transfer = |range: tt_isa::dram::DramRange, at, read| {
        words::Move {
            op: if read {
                words::MoveOp::Read
            } else {
                words::MoveOp::Write
            },
            channel: u32::from(range.channel().index()),
            port: 0,
            offset: range.offset() as u32,
            l1: at as u32,
            len: range.len() as u32,
        }
        .encode()
    };
    let mut batches = Vec::new();
    for tile in 0..cols.div_ceil(32) {
        let mut read = vec![transfer(indices.tile(0, 0), idx, true)];
        if tile == 0 {
            let half = bytes == 2;
            read.push(
                words::Fill {
                    op: if half {
                        words::FillOp::Halfwords
                    } else {
                        words::FillOp::Words
                    },
                    value: 0,
                    valid: 1 | (1 << 8),
                    dst: zero as u32,
                }
                .encode(),
            );
            read.push(
                words::L1Copy {
                    op: if half {
                        words::CopyOp::Halfwords
                    } else {
                        words::CopyOp::Words
                    },
                    src: (zero + TILE_DATA + u64::from(bytes)) as u32,
                    dst: (dst + TILE_DATA) as u32,
                    count: 1024,
                    src_stride: 0,
                    dst_stride: bytes,
                    reps: 0,
                    steps: words::RepSteps::NONE,
                }
                .encode(),
            );
        } else {
            read.push(transfer(output.slot(0), dst, true));
        }
        read.push(transfer(input.slot(tile), src, true));
        read.push(
            words::Pick {
                indices: idx as u32,
                source: src as u32,
                output: dst as u32,
                bound: cols as u32,
                first: (tile * 32) as u32,
                rows: rows as u32,
                shape: words::PickShape::new(bytes),
            }
            .encode(),
        );
        batches.push(TransferBatch {
            read,
            write: vec![transfer(output.slot(0), dst, false)],
        });
    }
    Ok(vec![vec![Step::Transfer {
        what: "resident indexed copies",
        depth: 1,
        batches,
    }]])
}
