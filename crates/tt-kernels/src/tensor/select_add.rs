//! Rows added into a tensor at the rows an index names.

use tt_isa::dm::words::{CopyOp, L1Copy, RepSteps};
use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};

use super::error::{Result, TensorError};
use super::work::{Job, Step};
use super::{DramTensor, Elem};
use crate::job::{read_part, slot, Entry};
use crate::l1::DATA_BASE;
use crate::laid::{Elementwise, TakesB};
use crate::memo::KeptPrograms;
use crate::sfpu::add_by_index::{self, N};
use crate::sfpu::kernel::Operands;

/// `out`'s rows plus `values`' rows at the rows `indices` name, in index order, written over `out` in place: Burn's
/// `select_add` along rows (an embedding's gradient), the indices resident (`[1, n]` I32) and never read by the host.
///
/// One job a group of `out`'s tile columns (no two jobs touch one byte), and in it a block every 32 indices, a tile of
/// them: that tile, `out`'s rows at them (`SELECT_ROWS`) and `values`' tile row; the kernel that makes the 32 additions
/// in order ([`add_by_index`]); and the sums back to their rows (`SCATTER_ROWS`, which writes the last of equal
/// indices). Both records read the indices along the tile's row 0, and the kernel down its column 0, where the gather
/// copies them. Both records' slots are unknown to the region's footprint check, so each block's gather waits for the
/// block before to be written out and released (`RELEASED`, `Release::Written`) and reads the sums it wrote: each
/// row's additions are made in index order, bit for bit Flex's loop. An index outside `out`'s rows is the select's
/// `DOMAIN`.
pub(crate) fn select_add_rows_jobs(
    out: &DramTensor,
    indices: &DramTensor,
    values: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    let n = indices.cols;
    out.expect("a select-add's table", Elem::F32)?;
    values.expect("a select-add's values", Elem::F32)?;
    indices.expect("a select-add's indices", Elem::I32)?;
    if n == 0
        || indices.rows != 1
        || (values.rows, values.cols) != (n, out.cols)
        || out.rows == 0
        || out.rows > i32::MAX as usize
        || !out.placement.owned()
    {
        return Err(TensorError::Shape(format!(
            "a select-add of [{}, {n}] indices and [{}, {}] values into an owned [{}, {}] table",
            indices.rows, values.rows, values.cols, out.rows, out.cols
        )));
    }
    let ct = out.grid()[1];
    // A block's slots: a group's columns of `out`'s rows, of `values` and of their sums, then the indices' tile.
    let room = ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(1) / 3;
    let width = ct
        .div_ceil(units.max(1))
        .clamp(1, room.min(SELECT_ADD_TILES));
    let [a_at, c_at, o_at, idx_at, end] =
        [0, width, 2 * width, 3 * width, 3 * width + 1].map(|n| slot(DATA_BASE, n));
    if u64::from(end) > tt_isa::l1::DATA.end {
        return Err(TensorError::Shape(
            "a select-add's slots are outside the data arena".into(),
        ));
    }
    crate::l1::note_planned_top(end.into());
    let (out_ref, bound) = (out.tensor_ref().encode(), out.rows as u32);
    let mut jobs = Vec::new();
    for g in 0..ct.div_ceil(width) {
        let (j0, j1) = (g * width, ((g + 1) * width).min(ct));
        let cols = j1 - j0;
        let mut job = Vec::new();
        for t in 0..n.div_ceil(N) {
            let count = (n - t * N).min(N);
            let sum = additions(cols, count, [a_at, idx_at, c_at, o_at])?;
            let tile = |x: &DramTensor, [i, j]: [usize; 2], at, port| {
                read_part(x.tile(i, j), 0..SLOT_BYTES, port, at)
            };
            let mut gather = vec![tile(indices, [0, t], idx_at, 0)];
            gather.extend((0..cols).map(|j| tile(values, [t, j0 + j], slot(c_at, j), 1 + j)));
            gather.push(
                record::SelectRows {
                    idx_at,
                    count: count as u32,
                    bound,
                    j0: j0 as u32,
                    cols: cols as u32,
                    stage_at: a_at,
                    word: record::SelectRowsWord::default(),
                }
                .encode(),
            );
            gather.extend(out_ref);
            gather.push(down_the_column(idx_at));
            let mut scatter = vec![record::ScatterRows {
                idx_at,
                count: count as u32,
                bound,
                j0: j0 as u32,
                cols: cols as u32,
                stage_at: o_at,
                word: record::ScatterRowsWord::default(),
            }
            .encode()];
            scatter.extend(out_ref);
            job.extend([
                Step::list("select-add gather", gather),
                sum,
                Step::list("select-add scatter", scatter),
            ]);
        }
        jobs.push(job);
    }
    Ok(jobs)
}

/// The 32 indices along row 0 of the tile at `index` copied down its column 0, where the kernel reads them: each
/// face's 16 to 16 rows, the second 16 two faces on. Row 0 stays as it was.
fn down_the_column(index: u32) -> Entry {
    L1Copy {
        op: CopyOp::Words,
        src: index + SLOT_DATA,
        dst: index + SLOT_DATA,
        count: 16,
        src_stride: 4,
        dst_stride: 16 * 4,
        reps: 2,
        steps: RepSteps {
            src: 256 * 4,
            dst: 512 * 4,
        },
    }
    .encode()
}

/// The kernel of a block of `count` rows over `tiles` tile columns: the rows at `a`, the indices' one tile at `index`,
/// the rows to add at `c`, the sums to `out`.
fn additions(tiles: usize, count: usize, at: [u32; 4]) -> Result<Step> {
    type Key = (usize, usize, [u32; 4]);
    static KEPT: KeptPrograms<Key, Step> = KeptPrograms::new("rows added by index");
    let key = (tiles, count, at);
    KEPT.get_or_try_build(key, (), |keep, &(tiles, count, [a, index, c, out]), ()| {
        let sums = Elementwise {
            operands: Operands::Ternary,
            code: crate::code::Code::plain(add_by_index::program(count)),
            tiles,
            a,
            b: Some(index),
            c: Some(c),
            out,
            takes_b: TakesB::One,
        };
        sums.step(keep, None).map_err(TensorError::Shape)
    })
}

/// The most tile columns one [`select_add_rows_jobs`] job takes: as a row select's group.
const SELECT_ADD_TILES: usize = 24;
