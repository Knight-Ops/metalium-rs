//! Rows of a table picked by an index the card holds, whole or a few taps of each.

use std::ops::Range;

use tt_isa::dm::{fill, record, words, TILE_DATA, TILE_SLOT};

use crate::job::{read_tile, slot, Entry};
use crate::tensor::{runs, DramTensor, Elem, Job, Result, Step, TensorError, TransferBatch};

/// Output tile columns a [`select_rows_jobs`] batch stages: each half of the
/// staging holds this many tiles (about 100 KB), and the two halves alternate
/// so NC writes one out while B reads the next.
pub(super) const SELECT_TILES: usize = 24;

/// The tiles of one [`select_taps_jobs`] batch, for an output of `rows` tile rows of `tiles`: a
/// batch is part of one row. As narrow as gives every unit a batch where the rows alone do not (a
/// decode step's one row of 64 tiles is 64 batches, not 3: a ragged batch fills its staged tiles'
/// other rows a word at a time, ~10 us a tile). Narrower where the unit with the most tiles then has
/// a tenth fewer: 65 rows of 16 on 120 units are 65 batches of 16, one a unit and 55 units idle, or
/// 1,040 of 1, 9 a unit. A tenth, since each batch reads its indices again and lengthens a trace.
pub(super) fn select_width(tiles: usize, rows: usize, units: usize) -> usize {
    let (rows, units) = (rows.max(1), units.max(1));
    // The most a unit does, in quarter tiles: a batch's own reads are taken as one.
    let most = |w: usize| (rows * tiles.div_ceil(w)).div_ceil(units) * (4 * w + 1);
    let whole = tiles.div_ceil((units / rows).max(1)).clamp(1, SELECT_TILES);
    let best = (1..=whole).rev().min_by_key(|&w| most(w)).unwrap_or(whole);
    if 10 * most(best) <= 9 * most(whole) {
        best
    } else {
        whole
    }
}

/// Batches a job of [`select_rows_jobs`] may hold before the work is split
/// over more tiles than there are.
pub(super) const SELECT_BATCHES: usize = 64;

/// A new `[n, table.cols]` tensor whose row `i` is row `indices[i]` of
/// `table`, bit for bit, `indices` an `[1, n]` I32 tensor on the card -- an
/// embedding's lookup, with no address built on the host: each batch reads
/// one tile of 32 indices and B's [`record::SELECT_ROWS`] turns them into
/// the table's face-row reads, so a lookup is `2 x` tile columns reads a
/// row, however many rows the table has. The job list depends on the shapes
/// alone (the index is read where it runs), so a trace replays it with the
/// indices it finds. An index outside `0..table.rows` stops the mover with
/// `DOMAIN` before it reads a datum.
///
/// `output`'s rows past `n` in its last tile row are zero (the batch's
/// `FILL`), its columns past `cols` are the table's.
///
/// With `block` (2, 4, 8 or 16; 1: as above) an index names that many rows, from a multiple of it
/// on: `output`, `[n block, table.cols]`, holds block `indices[i]` at rows `i block` on, each block
/// one read a face of a tile column (`record::SelectRowsWord::with_block`), and an index outside the
/// table's `table.rows / block` whole blocks is `DOMAIN`.
pub(crate) fn select_rows_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    block: usize,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    if indices.rows != 1 || !block.is_power_of_two() || block > 16 || table.rows < block {
        return Err(TensorError::Shape(format!(
            "blocks of {block} rows of [{}, {}] at [{}, {}] indices: 1, 2, 4, 8 or 16 rows, one \
             row of indices",
            table.rows, table.cols, indices.rows, indices.cols
        )));
    }
    select_taps_jobs(table, indices, table.rows / block, block, output, units)
}

/// The columns of a [`select_taps_jobs`] output for `taps` taps of `table`:
/// every tap but the last a whole number of tile columns, so each tap's
/// first column is a tile's.
pub fn select_taps_cols(table_cols: usize, taps: usize) -> usize {
    (taps - 1) * table_cols.div_ceil(32) * 32 + table_cols
}

/// [`select_rows_jobs`] for several index rows at once: `indices` is a
/// `[taps, n]` I32 tensor and `output`, `[n, select_taps_cols(table.cols,
/// taps)]`, holds at row `i` the rows `indices[t][i]` of `table` side by side,
/// tap `t` from tile column `t * ct` (`ct` the table's tile columns) -- an
/// im2col's patch matrix when the table is an NHWC activation and the
/// indices its windows. A tap's columns past `table.cols` are the table's
/// padding, as the last tap's are.
///
/// `bound` is the number of rows an index may name: `table.rows`, or one more
/// when the table's first padding row is in its last tile row (`table.rows %
/// 32 != 0`) and the caller has made it zero, so a padding tap reads zeros.
///
/// Tap `t`'s index is row `t % 32` of its index tile: the record reads its 32
/// indices from row 0 of the slot at `idx_at`, so `idx_at` is moved by that
/// row's place in the face layout. A batch is one output tile row and up to
/// [`SELECT_TILES`] of its tiles; it reads the (at most two) index tiles its
/// taps are in, then one record a tap.
///
/// `block` is how many rows an index names (one tap: [`select_blocks_jobs`]), `bound` in blocks. An
/// output tile row's `32 / block` indices are then part of their tile's row, which `idx_at` is moved
/// to in the same way.
pub(crate) fn select_taps_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    bound: usize,
    block: usize,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    let select = RowSelect::new(table, indices, bound, block, output)?;
    // One batch a tile row of the output and a group of its tap-major tiles: groups narrow
    // enough that the units share the tiles evenly ([`select_width`]).
    let tiles = indices.rows * table.grid()[1];
    let rows = output.grid()[0];
    let width = select_width(tiles, rows, units);
    let groups = tiles.div_ceil(width);
    let jobs = runs(rows * groups, units, SELECT_BATCHES)
        .into_iter()
        .map(|run| {
            let batches = run
                .enumerate()
                .map(|(i, item)| {
                    let (row, g) = (item / groups, item % groups);
                    select.batch(row, g * width..((g + 1) * width).min(tiles), i % 2)
                })
                .collect();
            vec![Step::Transfer {
                what: "resident row select",
                depth: 2,
                batches,
            }]
        });
    Ok(jobs.collect())
}

/// What [`select_taps_jobs`] reads, and where its jobs stage it.
struct RowSelect<'a> {
    table: &'a DramTensor,
    indices: &'a DramTensor,
    bound: usize,
    block: usize,
    output: &'a DramTensor,
    /// The index tiles a batch's taps are in, two at most.
    idx: u64,
    /// The tiles of two batches by turns, [`SELECT_TILES`] each.
    stage: u64,
    /// Where a BF16 table's rows of the other face-row parity are read first; 0 where none are.
    aside: u64,
}

impl<'a> RowSelect<'a> {
    fn new(
        table: &'a DramTensor,
        indices: &'a DramTensor,
        bound: usize,
        block: usize,
        output: &'a DramTensor,
    ) -> Result<Self> {
        indices.expect("resident row select indices", Elem::I32)?;
        let (taps, n) = (indices.rows, indices.cols);
        let rows = table.grid()[0] * 32;
        if n == 0
            || taps == 0
            || table.rows == 0
            || table.cols == 0
            || (block > 1 && taps > 1)
            || bound < table.rows / block
            || bound * block > rows
            || bound * block > i32::MAX as usize
            || [output.rows, output.cols] != [n * block, select_taps_cols(table.cols, taps)]
            || output.elem != table.elem
        {
            return Err(TensorError::Shape(
                "a resident row select needs [taps, n] indices, a bound within the table's tile \
                 rows and an [n, taps x cols] output of the table's"
                    .into(),
            ));
        }
        if !matches!(table.elem, Elem::BF16 | Elem::F32 | Elem::I32 | Elem::Bool) {
            return Err(TensorError::Elem {
                op: "a resident row select's table".into(),
                got: table.elem,
                wants: Elem::F32,
            });
        }
        let [idx, stage, aside] = select_slots(table.elem == Elem::BF16 && block == 1)?;
        Ok(RowSelect {
            table,
            indices,
            bound,
            block,
            output,
            idx,
            stage,
            aside,
        })
    }

    /// Whether the table is a BF16 one (roadmap W1, the BF16 lookup): its tiles staged at the FP32
    /// slots' stride, its rows of the other face-row parity read into an aside region first
    /// (`record::SelectRowsFlags::BF16`), one for every record in turn: B finishes a record's copies
    /// before it reads for the next.
    fn half(&self) -> bool {
        self.table.elem == Elem::BF16
    }

    /// The `tiles` of the output's tile row `row`, tap after tap, staged in the slots of `turn`.
    fn batch(&self, row: usize, tiles: Range<usize>, turn: usize) -> TransferBatch {
        let first = slot(self.stage, turn * SELECT_TILES);
        let count = 32.min(self.output.rows - row * 32);
        let mut read = self.read_indices(row, &tiles);
        if count < 32 {
            let fill = if self.half() {
                words::FillOp::Halfwords
            } else {
                words::FillOp::Words
            };
            let valid = fill::param(count as u32, 32);
            let below = |k| {
                words::Fill {
                    op: fill,
                    value: 0,
                    valid,
                    dst: slot(first, k) as u32,
                }
                .encode()
            };
            read.extend((0..tiles.len()).map(below));
        }
        self.select_taps(row, &tiles, first, &mut read);
        let write = tiles.enumerate().map(|(k, tile)| {
            let (to, from) = (self.output.tile(row, tile), slot(first, k));
            words::Move {
                op: words::MoveOp::Write,
                channel: u32::from(to.channel().index()),
                port: k as u32 % u32::from(tt_isa::dram::PORTS),
                offset: (to.offset() + TILE_DATA) as u32,
                l1: (from + TILE_DATA) as u32,
                len: if self.half() { 2048 } else { 4096 },
            }
            .encode()
        });
        TransferBatch {
            read,
            write: write.collect(),
        }
    }

    /// The index tile rows that the taps of `tiles` are in: at most two, as a batch holds at most
    /// `SELECT_TILES` < 32 taps.
    fn index_rows(&self, tiles: &Range<usize>) -> [usize; 2] {
        let ct = self.table.grid()[1];
        [tiles.start / ct / 32, (tiles.end - 1) / ct / 32]
    }

    fn read_indices(&self, row: usize, tiles: &Range<usize>) -> Vec<Entry> {
        let [one, two] = self.index_rows(tiles);
        (one..=two)
            .enumerate()
            .map(|(s, tr)| {
                let tile = self.indices.tile(tr, row / self.block);
                read_tile(tile, slot(self.idx, s), 0)
            })
            .collect()
    }

    /// One record a tap: its tile columns among `tiles`, their slots from `first`.
    fn select_taps(&self, row: usize, tiles: &Range<usize>, first: u64, read: &mut Vec<Entry>) {
        let (block, ct) = (self.block, self.table.grid()[1]);
        let count = 32.min(self.output.rows - row * 32);
        // The first of this tile row's indices, in the index tile's row.
        let index_at = tt_isa::dm::face_index(0, row % block * (32 / block)) as u64 * 4;
        let mut word = record::SelectRowsWord::default().with_block(block as u32);
        if self.half() {
            word = word.with(record::SelectRowsFlags::BF16);
            word = word.with_aside(self.aside as u32);
        }
        let mut k = tiles.start;
        while k < tiles.end {
            let (tap, j0) = (k / ct, k % ct);
            let j1 = ct.min(j0 + (tiles.end - k));
            let index_tile = usize::from(tap / 32 != self.index_rows(tiles)[0]);
            let q = (tap % 32) as u64;
            let tap_row = (q / 16 * 512 + q % 16 * 16) * 4;
            read.push(
                record::SelectRows {
                    idx_at: (slot(self.idx, index_tile) + tap_row + index_at) as u32,
                    count: (count / block) as u32,
                    bound: self.bound as u32,
                    j0: j0 as u32,
                    cols: (j1 - j0) as u32,
                    stage_at: slot(first, k - tiles.start) as u32,
                    word,
                }
                .encode(),
            );
            read.extend(self.table.tensor_ref().encode());
            k += j1 - j0;
        }
    }
}

/// Where [`select_taps_jobs`] stages: two index tiles, two batches' tiles, and, `with_aside`, the rows a
/// BF16 table's records read aside (else 0).
fn select_slots(with_aside: bool) -> Result<[u64; 3]> {
    let tiles = 2 * SELECT_TILES as u64 * TILE_SLOT;
    let aside_bytes = SELECT_TILES as u64 * 32 * 128;
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row select index tiles", 2 * TILE_SLOT, 64, 0..1);
    let slots = req.scratch("row select staged tiles", tiles, 64, 0..1);
    let aside =
        with_aside.then(|| req.scratch("row select BF16 aside rows", aside_bytes, 64, 0..1));
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    let aside = aside.map_or(0, |a| layout.addr(a));
    // The mover does not check that `SELECT_ROWS`'s slots are in the data
    // arena (`record::SELECT_ROWS`); they come from its plan, and this is the
    // check that says so.
    let arena = tt_isa::l1::DATA;
    if !arena.contains(idx, 2 * TILE_SLOT)
        || !arena.contains(stage, tiles)
        || (with_aside && !arena.contains(aside, aside_bytes))
    {
        return Err(TensorError::Shape(
            "the row select's slots are outside the data arena".into(),
        ));
    }
    Ok([idx, stage, aside])
}
