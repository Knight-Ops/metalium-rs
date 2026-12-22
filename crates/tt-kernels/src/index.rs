//! B copies selected raw datums using checked resident indices; no arithmetic.
use crate::tensor::{
    runs, DramTensor, Elem, Job, Pad, Placement, Result, Step, TensorError, TransferBatch,
};
use tt_isa::dm::{fill, op, record, TILE_DATA, TILE_SLOT};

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
        [
            if read { op::READ } else { op::WRITE },
            range.channel().index() as u32,
            0,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    let mut batches = Vec::new();
    for tile in 0..cols.div_ceil(32) {
        let mut read = vec![transfer(indices.tile(0, 0), idx, true)];
        if tile == 0 {
            let half = bytes == 2;
            read.push([
                if half { op::FILL_HALFWORDS } else { op::FILL },
                0,
                1 | (1 << 8),
                zero as u32,
                0,
                0,
                0,
                0,
            ]);
            read.push([
                if half {
                    op::COPY_HALFWORDS
                } else {
                    op::COPY_WORDS
                },
                (zero + TILE_DATA + u64::from(bytes)) as u32,
                (dst + TILE_DATA) as u32,
                1024,
                0,
                bytes,
                0,
                0,
            ]);
        } else {
            read.push(transfer(output.slot(0), dst, true));
        }
        read.push(transfer(input.slot(tile), src, true));
        read.push([
            op::INDEX_PICK,
            idx as u32,
            src as u32,
            dst as u32,
            cols as u32,
            (tile * 32) as u32,
            rows as u32,
            bytes,
        ]);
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

/// Most indices a row [`pick_many_jobs`] takes (its L1 holds two tiles an index column).
pub const PICK_MANY_MAX: usize = 16;

/// The list entries one [`pick_many_jobs`] batch takes for a block of `rows` rows (at most 32),
/// `cols` columns and `k` indices a row: the indices' read and the output's zeroing, each index
/// column copied in and out (a copy a face's rows), and each source tile's read and `k` picks.
fn pick_many_entries(rows: usize, cols: usize, k: usize) -> usize {
    let halves = rows.min(32).div_ceil(16);
    3 + 2 * k * halves + cols.div_ceil(32) * (1 + k)
}

/// Whether [`crate::session::Session::pick_columns`] takes `k` indices a row of a `[rows, cols]`
/// input in one op: `k` 1 (any row), or 2 to [`PICK_MANY_MAX`] where a block's picks fit one
/// transfer batch (`tt_isa::dm::LIST_MAX`; at `k` 8, rows of up to 26 tiles).
pub fn picks_fit(rows: usize, cols: usize, k: usize) -> bool {
    k == 1
        || ((2..=PICK_MANY_MAX).contains(&k)
            && rows > 0
            && pick_many_entries(rows, cols, k) + 2 < tt_isa::dm::LIST_MAX as usize / 2)
}

/// `input[r, indices[r, j]]` into `output[r, j]` for a block of at most 32 rows and `k` (2 to
/// [`PICK_MANY_MAX`]) indices a row, one batch, raw 32-bit datums. The mover's `INDEX_PICK`
/// picks column 0 of its index tile into column 0 of its output, so each index column `j` is
/// copied to column 0 of a tile of its own first (`COPY_WORDS`, a face's rows a copy), picked
/// from every source tile into column 0 of another, then copied into column `j` of the output,
/// which starts zero. An index outside `0..cols` stops the mover (`DOMAIN`) at its first pick,
/// before the output is written, as [`jobs`]' do.
pub(crate) fn pick_many_jobs(
    input: &Placement,
    indices: &DramTensor,
    output: &Placement,
    [rows, cols]: [usize; 2],
) -> Result<Vec<Job>> {
    indices.expect("resident gather indices", Elem::I32)?;
    let k = indices.cols;
    let tiles = cols.div_ceil(32);
    if rows == 0
        || rows > 32
        || cols == 0
        || cols > i32::MAX as usize
        || k < 2
        || !picks_fit(rows, cols, k)
        || indices.rows != rows
    {
        return Err(TensorError::Shape(format!(
            "a pick of {k} columns a row from [{rows}, {cols}]: up to 32 rows, 2 to \
             {PICK_MANY_MAX} indices a row, one transfer batch's picks"
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("resident indices", TILE_SLOT, 64, 0..1);
    let src = req.scratch("indexed source tile", TILE_SLOT, 64, 0..1);
    let out = req.scratch("indexed output tile", TILE_SLOT, 64, 0..1);
    let zero = req.scratch("indexed output initialization", TILE_SLOT, 64, 0..1);
    let column_idx: Vec<_> = (0..k)
        .map(|_| req.scratch("an index column", TILE_SLOT, 64, 0..1))
        .collect();
    let column_out: Vec<_> = (0..k)
        .map(|_| req.scratch("a picked column", TILE_SLOT, 64, 0..1))
        .collect();
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, src, out, zero) = (
        layout.addr(idx),
        layout.addr(src),
        layout.addr(out),
        layout.addr(zero),
    );
    let column_idx: Vec<u64> = column_idx.into_iter().map(|s| layout.addr(s)).collect();
    let column_out: Vec<u64> = column_out.into_iter().map(|s| layout.addr(s)).collect();
    let transfer = |range: tt_isa::dram::DramRange, at: u64, read| {
        [
            if read { op::READ } else { op::WRITE },
            range.channel().index() as u32,
            0,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    // Column `from` of tile `a`'s rows to column `to` of tile `b`, a face's rows a copy.
    let column = |a: u64, from: usize, b: u64, to: usize| {
        (0..rows.div_ceil(16)).map(move |half| {
            let at = |t: u64, c: usize| {
                (t + TILE_DATA + 4 * tt_isa::dm::face_index(16 * half, c) as u64) as u32
            };
            [
                op::COPY_WORDS,
                at(a, from),
                at(b, to),
                (rows - 16 * half).min(16) as u32,
                64,
                64,
                0,
                0,
            ]
        })
    };
    let mut read = vec![
        transfer(indices.tile(0, 0), idx, true),
        [op::FILL, 0, 1 | (1 << 8), zero as u32, 0, 0, 0, 0],
        [
            op::COPY_WORDS,
            (zero + TILE_DATA + 4) as u32,
            (out + TILE_DATA) as u32,
            1024,
            0,
            4,
            0,
            0,
        ],
    ];
    for (j, &c) in column_idx.iter().enumerate() {
        read.extend(column(idx, j, c, 0));
    }
    for tile in 0..tiles {
        read.push(transfer(input.slot(tile), src, true));
        for (&c, &o) in column_idx.iter().zip(&column_out) {
            read.push([
                op::INDEX_PICK,
                c as u32,
                src as u32,
                o as u32,
                cols as u32,
                (tile * 32) as u32,
                rows as u32,
                4,
            ]);
        }
    }
    for (j, &o) in column_out.iter().enumerate() {
        read.extend(column(o, 0, out, j));
    }
    Ok(vec![vec![Step::Transfer {
        what: "resident indexed copies",
        depth: 1,
        batches: vec![TransferBatch {
            read,
            write: vec![transfer(output.slot(0), out, false)],
        }],
    }]])
}

/// Output tile columns a [`select_rows_jobs`] batch stages: each half of the
/// staging holds this many tiles (about 100 KB), and the two halves alternate
/// so NC writes one out while B reads the next.
const SELECT_TILES: usize = 24;

/// Batches a job of [`select_rows_jobs`] may hold before the work is split
/// over more tiles than there are.
const SELECT_BATCHES: usize = 64;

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
pub(crate) fn select_rows_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    select_taps_jobs(table, indices, table.rows, output, units)
}

/// Tile columns a [`select_dense_jobs`] batch gathers: each pick's are one 2 KB read.
const DENSE_TILES: usize = 16;

/// Whether a row select of `n` picks from a table of `rows` is faster through a dense copy of the
/// table ([`dense_rows_jobs`], [`select_dense_jobs`]) than by face rows: where a row is picked four
/// times or more on average. A tile column of one row costs B about 0.96 us to copy; of one pick,
/// about 0.36 us as two face rows (0.18 us each) and 0.1 us as a share of a tilize and a read
/// (card 0, `1797794375`, `1797795006`, `step58_tile_layout`).
pub fn dense_pays(n: usize, rows: usize) -> bool {
    n >= 4 * rows
}

/// A `[rows, cols]` table's rows laid dense ([`dense_rows_jobs`]' layout): its slots, `[rows,
/// ceil(ceil(cols / 32) / 32)]` tiles of 1,024 datums, row `r`'s 32-bit datums in order in the
/// slots of tile row `r`. Not a tensor of rows and columns: only [`select_dense_jobs`] reads it
/// (`Session::select_dense`). Made by a copy of a table (`Session::dense_rows`) or by a product
/// that writes its result so (`Session::matmul_grouped_dense`).
#[derive(Debug)]
pub struct DenseRows {
    slots: DramTensor,
    /// The table's rows and columns.
    pub rows: usize,
    pub cols: usize,
    /// What a row's datums past `cols`, to its last tile column's end, hold: the padding
    /// columns of a select from it.
    pub pad: Pad,
}

impl DenseRows {
    /// `slots` as the dense rows of a `[rows, cols]` table, F32, checked for shape.
    pub(crate) fn new(slots: DramTensor, rows: usize, cols: usize, pad: Pad) -> Result<DenseRows> {
        let ct = cols.div_ceil(32);
        if rows == 0
            || cols == 0
            || slots.grid() != [rows, ct.div_ceil(32)]
            || slots.elem != Elem::F32
        {
            return Err(TensorError::Shape(format!(
                "the dense rows of a [{rows}, {cols}] table: F32 slots [{rows}, {}] tiles, not \
                 {:?} [{}, {}]",
                ct.div_ceil(32),
                slots.elem,
                slots.grid()[0],
                slots.grid()[1]
            )));
        }
        Ok(DenseRows {
            slots,
            rows,
            cols,
            pad,
        })
    }

    /// Its slots: storage, not a matrix.
    pub fn slots(&self) -> &DramTensor {
        &self.slots
    }

    /// Its slots, to keep as a tensor (a backend's buffer) or free; [`DenseRows::from_slots`]
    /// takes them back.
    pub fn into_slots(self) -> DramTensor {
        self.slots
    }

    /// Slots that [`DenseRows::into_slots`] gave, taken back as the dense rows of the `[rows,
    /// cols]` table they were, whose padding columns hold what `pad` says. The shape is checked;
    /// that they are a table's dense rows is the caller's word.
    pub fn from_slots(slots: DramTensor, rows: usize, cols: usize, pad: Pad) -> Result<DenseRows> {
        DenseRows::new(slots, rows, cols, pad)
    }
}

/// `table`'s rows laid dense: `[table.rows, s]` slots, `s = ceil(tile columns / 32)`, row `r`'s
/// 32-bit datums in order in the slots of tile row `r`, 1,024 each. Its whole tile columns, so the
/// padding past `table.cols` goes along. Not a tensor of rows and columns: only
/// [`select_dense_jobs`] reads it.
pub(crate) fn dense_rows_jobs(
    table: &DramTensor,
    dense: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    let (rows, ct) = (table.rows, table.grid()[1]);
    if dense.grid() != [rows, ct.div_ceil(32)] || dense.elem != table.elem {
        return Err(TensorError::Shape(
            "a dense copy has a slot a row for every 32 tile columns".into(),
        ));
    }
    crate::tensor::face_row_jobs(
        table,
        rows * ct,
        |item| (item / ct, item % ct),
        |item, half| {
            let (r, j) = (item / ct, item % ct);
            let at = TILE_DATA + (j % 32) as u64 * 128 + half * 64;
            Some((dense.tile(r, j / 32), at))
        },
        None,
        units,
        "rows laid dense",
    )
}

/// [`select_rows_jobs`] from `table`'s dense copy ([`dense_rows_jobs`]), bit for bit the same
/// output: each batch reads a tile of 32 indices and, for up to [`DENSE_TILES`] tile columns, each
/// pick's datums in one read ([`record::SELECT_ROWS_DENSE`]) into a row-major block, which B lays
/// out as tiles ([`op::TILIZE`]) and NC writes. `rows` the table's, which an index may not reach.
pub(crate) fn select_dense_jobs(
    dense: &DramTensor,
    rows: usize,
    indices: &DramTensor,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    indices.expect("resident row select indices", Elem::I32)?;
    let n = indices.cols;
    let [ort, ct] = output.grid();
    if indices.rows != 1
        || n == 0
        || output.rows != n
        || rows == 0
        || rows > i32::MAX as usize
        || dense.grid() != [rows, ct.div_ceil(32)]
        || output.elem != dense.elem
    {
        return Err(TensorError::Shape(
            "a row select from a dense copy needs [1, n] indices and an [n, cols] output of the \
             table's"
                .into(),
        ));
    }
    let block = DENSE_TILES as u64 * 32 * 128;
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row select index tile", TILE_SLOT, 64, 0..1);
    let rows_at = req.scratch("row select dense rows", block + 64, 64, 0..1);
    let slots = req.scratch(
        "row select staged tiles",
        2 * DENSE_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // A GDDR read's two ends are congruent mod 64, and a slot's datums start at `TILE_DATA`.
    let rows_at = layout.addr(rows_at) + TILE_DATA;
    // The mover does not check the record's slots against the data arena: this does.
    if !tt_isa::l1::DATA.contains(idx, TILE_SLOT)
        || !tt_isa::l1::DATA.contains(rows_at, block)
        || !tt_isa::l1::DATA.contains(stage, 2 * DENSE_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the row select's slots are outside the data arena".into(),
        ));
    }
    // As wide as leaves every unit a batch, a power of two so that none is in two slots.
    let width = ct
        .div_ceil((units.max(1) / ort.max(1)).max(1))
        .clamp(1, DENSE_TILES);
    let width = 1 << width.ilog2();
    let groups = ct.div_ceil(width);
    let dense_ref = dense.tensor_ref().encode();
    let batch = |b: usize, item: usize| {
        let (oi, j0) = (item / groups, item % groups * width);
        let cols = width.min(ct - j0);
        let count = 32.min(n - oi * 32) as u32;
        let first = stage + (b % 2 * DENSE_TILES) as u64 * TILE_SLOT;
        let range = indices.tile(0, oi);
        let mut read = vec![
            [
                op::READ,
                range.channel().index() as u32,
                0,
                range.offset() as u32,
                idx as u32,
                range.len() as u32,
                0,
                0,
            ],
            [
                record::SELECT_ROWS,
                idx as u32,
                count,
                rows as u32,
                (j0 / 32) as u32,
                cols as u32,
                rows_at as u32,
                record::SELECT_ROWS_DENSE | ((j0 % 32) as u32) << record::SELECT_ROWS_ASIDE_SHIFT,
            ],
        ];
        read.extend(dense_ref);
        let slot = |k: usize| first + k as u64 * TILE_SLOT + TILE_DATA;
        // Each waits for the reads before it; rows past `count` are zero.
        read.extend((0..cols).map(|k| {
            [
                op::TILIZE,
                (rows_at + k as u64 * 128) as u32,
                cols as u32 * 128,
                slot(k) as u32,
                fill::param(count, 32),
                0,
                0,
                0,
            ]
        }));
        let write = (0..cols)
            .map(|k| {
                let to = output.tile(oi, j0 + k);
                [
                    op::WRITE,
                    to.channel().index() as u32,
                    k as u32 % tt_isa::dram::PORTS as u32,
                    (to.offset() + TILE_DATA) as u32,
                    slot(k) as u32,
                    4096,
                    0,
                    0,
                ]
            })
            .collect();
        TransferBatch { read, write }
    };
    Ok(runs(ort * groups, units, SELECT_BATCHES)
        .into_iter()
        .map(|run| {
            vec![Step::Transfer {
                what: "row select from dense rows",
                depth: 2,
                batches: run.enumerate().map(|(b, item)| batch(b, item)).collect(),
            }]
        })
        .collect())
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
pub(crate) fn select_taps_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    bound: usize,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    indices.expect("resident row select indices", Elem::I32)?;
    let (taps, n) = (indices.rows, indices.cols);
    let [trt, ct] = table.grid();
    if n == 0
        || taps == 0
        || table.rows == 0
        || table.cols == 0
        || bound < table.rows
        || bound > trt * 32
        || bound > i32::MAX as usize
        || [output.rows, output.cols] != [n, select_taps_cols(table.cols, taps)]
        || output.elem != table.elem
    {
        return Err(TensorError::Shape(
            "a resident row select needs [taps, n] indices, a bound within the table's tile \
             rows and an [n, taps x cols] output of the table's"
                .into(),
        ));
    }
    // A BF16 table (roadmap W1, the BF16 lookup): its tiles staged at the FP32 slots' stride,
    // its rows of the other face-row parity read into an aside region first
    // (`record::SELECT_ROWS_BF16`), one for every record in turn: B finishes a record's copies
    // before it reads for the next.
    let half = match table.elem {
        Elem::BF16 => true,
        Elem::F32 | Elem::I32 | Elem::Bool => false,
        other => {
            return Err(TensorError::Elem {
                op: "a resident row select's table".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    let aside_bytes = if half {
        SELECT_TILES as u64 * 32 * 128
    } else {
        0
    };
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row select index tiles", 2 * TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "row select staged tiles",
        2 * SELECT_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let aside = half.then(|| req.scratch("row select BF16 aside rows", aside_bytes, 64, 0..1));
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    let aside = aside.map_or(0, |a| layout.addr(a));
    // The mover does not check that `SELECT_ROWS`'s slots are in the data
    // arena (`record::SELECT_ROWS`); they come from its plan, and this is the
    // check that says so.
    if !tt_isa::l1::DATA.contains(idx, 2 * TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, 2 * SELECT_TILES as u64 * TILE_SLOT)
        || (half && !tt_isa::l1::DATA.contains(aside, aside_bytes))
    {
        return Err(TensorError::Shape(
            "the row select's slots are outside the data arena".into(),
        ));
    }
    let ort = output.grid()[0];
    // One batch a tile row of the output and a group of its tap-major tiles: groups narrow
    // enough for every unit to have one (a decode step's one row of 64 tiles is 64 groups, not
    // 3), since a ragged batch fills its staged tiles' other rows one word at a time (~10 us a
    // tile).
    let tiles = taps * ct;
    let width = tiles
        .div_ceil((units.max(1) / ort.max(1)).max(1))
        .clamp(1, SELECT_TILES);
    let groups = tiles.div_ceil(width);
    let table_ref = table.tensor_ref().encode();
    let mut jobs = Vec::new();
    for run in runs(ort * groups, units, SELECT_BATCHES) {
        let batches = run
            .enumerate()
            .map(|(b, item)| {
                let (oi, g) = (item / groups, item % groups);
                let (k0, k1) = (g * width, ((g + 1) * width).min(tiles));
                let count = 32.min(n - oi * 32);
                let first = stage + (b % 2 * SELECT_TILES) as u64 * TILE_SLOT;
                // The index tile rows this group's taps are in: at most two,
                // as a group holds at most `SELECT_TILES` < 32 taps.
                let tile_rows = [k0 / ct / 32, (k1 - 1) / ct / 32];
                let mut read = Vec::new();
                for (s, &tr) in tile_rows.iter().enumerate() {
                    if s == 1 && tr == tile_rows[0] {
                        break;
                    }
                    let range = indices.tile(tr, oi);
                    read.push([
                        op::READ,
                        range.channel().index() as u32,
                        0,
                        range.offset() as u32,
                        (idx + s as u64 * TILE_SLOT) as u32,
                        range.len() as u32,
                        0,
                        0,
                    ]);
                }
                if count < 32 {
                    for k in 0..k1 - k0 {
                        let at = first + k as u64 * TILE_SLOT;
                        read.push([
                            if half { op::FILL_HALFWORDS } else { op::FILL },
                            0,
                            fill::param(count as u32, 32),
                            at as u32,
                            0,
                            0,
                            0,
                            0,
                        ]);
                    }
                }
                // One record a tap: its tile columns in this group.
                let mut k = k0;
                while k < k1 {
                    let (t, j0) = (k / ct, k % ct);
                    let j1 = ct.min(j0 + (k1 - k));
                    let slot = idx + if t / 32 == tile_rows[0] { 0 } else { TILE_SLOT };
                    let q = (t % 32) as u64;
                    let row = (q / 16 * 512 + q % 16 * 16) * 4;
                    read.push([
                        record::SELECT_ROWS,
                        (slot + row) as u32,
                        count as u32,
                        bound as u32,
                        j0 as u32,
                        (j1 - j0) as u32,
                        (first + (k - k0) as u64 * TILE_SLOT) as u32,
                        if half {
                            record::SELECT_ROWS_BF16
                                | ((aside / 64) as u32) << record::SELECT_ROWS_ASIDE_SHIFT
                        } else {
                            0
                        },
                    ]);
                    read.extend(table_ref);
                    k += j1 - j0;
                }
                let write = (k0..k1)
                    .map(|k| {
                        let to = output.tile(oi, k);
                        let slot = first + (k - k0) as u64 * TILE_SLOT;
                        [
                            op::WRITE,
                            to.channel().index() as u32,
                            (k - k0) as u32 % tt_isa::dram::PORTS as u32,
                            (to.offset() + TILE_DATA) as u32,
                            (slot + TILE_DATA) as u32,
                            if half { 2048 } else { 4096 },
                            0,
                            0,
                        ]
                    })
                    .collect();
                TransferBatch { read, write }
            })
            .collect();
        jobs.push(vec![Step::Transfer {
            what: "resident row select",
            depth: 2,
            batches,
        }]);
    }
    Ok(jobs)
}

/// Tile columns a [`scatter_rows_jobs`] batch stages, as [`SELECT_TILES`].
const SCATTER_TILES: usize = 24;

/// The fewest indices a [`scatter_rows_jobs`] job writes when it splits one batch's indices
/// between jobs.
pub(crate) const SCATTER_SPLIT_ROWS: usize = 4;

/// What a row scatter promises where an index repeats ([`scatter_rows_jobs`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Repeats {
    /// The last one's row is written: past 32 indices, one unit holds every batch of a tile column.
    LastWins,
    /// No promise for that row, whose datums may come from any of its indices; every row named
    /// once is written exactly. The batches are then dealt over the units. For a caller whose
    /// repeats all name one spare row it writes itself afterwards (`Session::route_pages`).
    Unordered,
}

/// The work [`scatter_rows_jobs`] can share between units, for a session to choose them by:
/// each job's tile columns, and for one batch of indices (32 or fewer) its index ranges too.
pub(crate) fn scatter_rows_work(dst: &DramTensor, n: usize, values_tiles: usize) -> usize {
    if n <= 32 {
        dst.grid()[1] * n.div_ceil(SCATTER_SPLIT_ROWS)
    } else {
        values_tiles
    }
}

/// `values`' rows written over rows of `dst` in place, `dst` row `indices[i]`
/// becoming `values` row `i` -- Burn's `scatter_nd` with `Assign` over whole
/// rows, a cache write at a position the card holds -- with no host address:
/// each batch reads one tile of 32 indices and the values' tile row, and NC's
/// [`record::SCATTER_ROWS`] turns them into the destination's face-row
/// writes. `indices` is a resident I32 tensor, `[1, n]` or (`column`) `[n,
/// 1]`, and `values` is `[n, dst.cols]` of `dst`'s element.
///
/// The job list depends on the shapes alone (the indices are read where they
/// run), so a trace replays it with the indices it finds. An index outside
/// `0..dst.rows` stops the mover with `DOMAIN` before that batch writes a
/// datum. When indices repeat, the last one's row is written, at any spread:
/// each job owns a group of tile columns for every index (no two units write
/// one address), its batches in index order, a batch's writes acknowledged
/// before the next batch's are issued (the writer's credit pop), and within a
/// batch the record writes a repeated row once, from its last index. With one
/// batch of indices (32 or fewer: a decode step's row a head), units left
/// over after the column groups split the indices into ranges, at least
/// [`SCATTER_SPLIT_ROWS`] each: every job reads every index, and a
/// repeated row is written only by the job whose range holds its last index
/// (`record::scatter_rows_range`), so still once.
///
/// That order keeps more than 32 indices of one tile column on one unit. Under
/// [`Repeats::Unordered`] the units past the column groups take runs of the batches instead, up
/// to one unit a batch. Units then write different rows of one tile, and neighbouring face rows
/// share a 64-byte GDDR word (a tile's data starts 16 bytes into one): writes of 64 bytes at
/// 16-byte congruence, as one unit's own through several ports.
pub(crate) fn scatter_rows_jobs(
    dst: &DramTensor,
    indices: &DramTensor,
    values: crate::tensor::BlockOperand<'_>,
    column: bool,
    repeats: Repeats,
    units: usize,
) -> Result<Vec<Job>> {
    // The values' block: whole tiles of its tensor, each tile read where it lies.
    if !crate::tensor::block_fits(values.tensor, values.at, values.dims) {
        return Err(TensorError::Shape(format!(
            "a row scatter's values: a [{}, {}] block at {:?} of a [{}, {}] tensor is not whole \
             tiles",
            values.dims[0], values.dims[1], values.at, values.tensor.rows, values.tensor.cols
        )));
    }
    let (v0, vt) = ([values.at[0] / 32, values.at[1] / 32], values.tensor);
    indices.expect("resident row scatter indices", Elem::I32)?;
    let n = if column { indices.rows } else { indices.cols };
    let one = if column { indices.cols } else { indices.rows };
    if !dst.placement.owned() {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    if n == 0
        || one != 1
        || dst.rows == 0
        || dst.cols == 0
        || dst.rows > i32::MAX as usize
        || values.dims != [n, dst.cols]
        || vt.elem != dst.elem
    {
        return Err(TensorError::Shape(format!(
            "a resident row scatter needs [1, n] or [n, 1] indices and [n, {}] values of {:?}: \
             got {:?} indices of [{}, {}] and [{}, {}] {:?} values",
            dst.cols,
            dst.elem,
            [indices.rows, indices.cols],
            indices.rows,
            indices.cols,
            values.dims[0],
            values.dims[1],
            vt.elem,
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row scatter index tiles", 2 * TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "row scatter staged tiles",
        2 * SCATTER_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // The mover does not check that `SCATTER_ROWS`'s slots are in the data
    // arena (`record::SCATTER_ROWS`); they come from this plan, and this is
    // the check that says so.
    if !tt_isa::l1::DATA.contains(idx, 2 * TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, 2 * SCATTER_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the row scatter's slots are outside the data arena".into(),
        ));
    }
    let ct = dst.grid()[1];
    // Column groups, as many as there are units to share them (each a job):
    // a job holds every index batch of its columns, in order.
    let width = ct.div_ceil(units.max(1)).clamp(1, SCATTER_TILES);
    let groups = ct.div_ceil(width);
    // One batch: the units past the groups split its indices.
    let parts = if n <= 32 {
        (units.max(1) / groups).clamp(1, n.div_ceil(SCATTER_SPLIT_ROWS))
    } else {
        1
    };
    let ranges: Vec<std::ops::Range<usize>> = (0..parts)
        .map(|p| p * n / parts..(p + 1) * n / parts)
        .collect();
    // More batches: one job a group holds them all, in order, or runs of them dealt over the units.
    let total = n.div_ceil(32);
    let shares = match repeats {
        Repeats::Unordered => (units.max(1) / groups).clamp(1, total),
        Repeats::LastWins => 1,
    };
    let shares: Vec<std::ops::Range<usize>> = (0..shares)
        .map(|q| q * total / shares..(q + 1) * total / shares)
        .collect();
    let dst_ref = dst.tensor_ref().encode();
    // A BF16 tensor's rows are 32-byte face-rows (a BF16 KV cache); no other packed one is taken.
    let half = match dst.elem {
        Elem::BF16 => record::SCATTER_ROWS_BF16,
        Elem::Packed(_) => {
            return Err(TensorError::Elem {
                op: "a resident row scatter".into(),
                got: dst.elem,
                wants: Elem::F32,
            })
        }
        _ => 0,
    };
    let flags = half
        | if column {
            record::SCATTER_ROWS_COLUMN
        } else {
            0
        };
    let read = |range: tt_isa::dram::DramRange, at: u64, port: usize| {
        [
            op::READ,
            range.channel().index() as u32,
            (port % tt_isa::dram::PORTS as usize) as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    let jobs = (0..groups)
        .flat_map(|g| shares.iter().map(move |q| (g, q.clone())))
        .flat_map(|(g, q)| ranges.iter().map(move |r| (g, q.clone(), r.clone())))
        .map(|(g, share, rows)| {
            let (j0, j1) = (g * width, ((g + 1) * width).min(ct));
            let flags = if parts > 1 {
                flags | record::scatter_rows_range(rows.start as u32..rows.end as u32)
            } else {
                flags
            };
            let batches = share
                .enumerate()
                .map(|(i, b)| {
                    let at = idx + (i % 2) as u64 * TILE_SLOT;
                    let first = stage + (i % 2 * SCATTER_TILES) as u64 * TILE_SLOT;
                    let index_tile = if column {
                        indices.tile(b, 0)
                    } else {
                        indices.tile(0, b)
                    };
                    // Sixteen indices or fewer sit in face 0, which the record reads alone:
                    // its row 0 (`[1, n]`), or its first rows' column 0 (`[n, 1]`), from
                    // `TILE_DATA` on. A decode step's one position is 64 bytes, not the tile.
                    let count = 32.min(n - b * 32) as u64;
                    let read_index = if count <= 16 {
                        let len = if column { count * 64 } else { 64 };
                        let mut r = read(index_tile, at, 0);
                        r[3] = (index_tile.offset() + TILE_DATA) as u32;
                        r[4] = (at + TILE_DATA) as u32;
                        r[5] = len as u32;
                        r
                    } else {
                        read(index_tile, at, 0)
                    };
                    let mut read_side = vec![read_index];
                    for j in j0..j1 {
                        let slot = first + (j - j0) as u64 * TILE_SLOT;
                        read_side.push(read(vt.tile(v0[0] + b, v0[1] + j), slot, j - j0 + 1));
                    }
                    let mut write = vec![[
                        record::SCATTER_ROWS,
                        at as u32,
                        32.min(n - b * 32) as u32,
                        dst.rows as u32,
                        j0 as u32,
                        (j1 - j0) as u32,
                        first as u32,
                        flags,
                    ]];
                    write.extend(dst_ref);
                    TransferBatch {
                        read: read_side,
                        write,
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "resident row scatter",
                depth: 2,
                batches,
            }]
        })
        .collect();
    Ok(jobs)
}

/// The tile columns of a segment a [`scatter_row_segments_jobs`] job takes, to deal its jobs by.
pub(crate) fn scatter_row_segments_work(values: crate::tensor::BlockOperand<'_>) -> usize {
    values.dims[1].div_ceil(32)
}

/// One row of `dst` written in place from values that lie as `g` stored rows, side by side:
/// `values` is a `[g, S]` block, and its row `k` (a *segment*) becomes `dst`'s columns
/// `k S..(k + 1) S` of row `indices[0]` -- [`scatter_rows_jobs`]'s write of the `[1, g S]` row
/// those segments make, with no repack of them into that row first. A decode step's keys or
/// values as a per-head norm or RoPE leaves them (`[kv_heads, head_dim]`, a head a stored row),
/// written into a position-major cache's row (`[max_len, kv_heads head_dim]`): any model, any
/// head count up to 32 and any head width that is whole tiles.
///
/// `indices` is one resident I32 index (`[1, 1]`), read where it lies, so a trace replays the job
/// list with the index it finds; one outside `0..dst.rows` stops the mover with `DOMAIN` before a
/// datum is written. `S` is a multiple of 32 and `g S` is `dst`'s width; the block starts on a tile
/// column, and its `g` rows lie in one tile row (from any row of it: a card's heads of a cache
/// placed by heads). `values` and `dst` share an element: 32-bit, or BF16 (32-byte face-rows).
/// Anything else is refused by name.
///
/// Each job takes a group of the block's tile columns, in order over the units (as many as the
/// block's tile columns, at most), and reads them whole, with the index. B then copies the index into the index slot's first `r + 1` words (`r` the block's
/// last row in its tile row; `op::COPY_WORDS`, which waits for the reads), and NC writes each
/// segment by its own [`record::SCATTER_ROWS`]: staged row `r_k` (segment `k`'s) at the index in
/// word `r_k`, the record's indices `0..=r_k` (each the step's index) and its range `r_k` alone.
/// No later index of a record names its row, so the record writes it, once (the record's
/// last-index rule), and no two records or jobs write one address.
pub(crate) fn scatter_row_segments_jobs(
    dst: &DramTensor,
    indices: &DramTensor,
    values: crate::tensor::BlockOperand<'_>,
    units: usize,
) -> Result<Vec<Job>> {
    let vt = values.tensor;
    let [g, width] = values.dims;
    let [a0, a1] = values.at;
    indices.expect("resident segment scatter index", Elem::I32)?;
    if !dst.placement.owned() {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    let r0 = a0 % 32;
    if [indices.rows, indices.cols] != [1, 1]
        || g == 0
        || width == 0
        || width % 32 != 0
        || a1 % 32 != 0
        || r0 + g > 32
        || a0 + g > vt.rows
        || a1 + width > vt.cols
        || g.checked_mul(width) != Some(dst.cols)
        || dst.rows == 0
        || dst.rows > i32::MAX as usize
        || vt.elem != dst.elem
    {
        return Err(TensorError::Shape(format!(
            "a resident segment scatter needs one index ([1, 1]) and a [g, S] block of {:?} \
             values, S whole tiles and g S = {} (the row's width), its rows in one tile row from \
             a tile column: got [{}, {}] indices and a [{g}, {width}] {:?} block at {:?} of a \
             [{}, {}] tensor",
            dst.elem, dst.cols, indices.rows, indices.cols, vt.elem, values.at, vt.rows, vt.cols,
        )));
    }
    let half = match dst.elem {
        Elem::BF16 => record::SCATTER_ROWS_BF16,
        Elem::Packed(_) => {
            return Err(TensorError::Elem {
                op: "a resident segment scatter".into(),
                got: dst.elem,
                wants: Elem::F32,
            })
        }
        _ => 0,
    };
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("segment scatter index tile", TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "segment scatter staged tiles",
        SCATTER_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // As `scatter_rows_jobs`: the mover does not check `SCATTER_ROWS`'s slots are in the data
    // arena; this plan placed them, and this is the check that says so.
    if !tt_isa::l1::DATA.contains(idx, TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, SCATTER_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the segment scatter's slots are outside the data arena".into(),
        ));
    }
    let ct = width / 32;
    let (tr, c0) = (a0 / 32, a1 / 32);
    let per_job = ct.div_ceil(units.max(1)).clamp(1, SCATTER_TILES);
    let dst_ref = dst.tensor_ref().encode();
    let read = |range: tt_isa::dram::DramRange, at: u64, port: usize| {
        [
            op::READ,
            range.channel().index() as u32,
            (port % tt_isa::dram::PORTS as usize) as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    // The index: its first face-row (64 bytes, the step's one index in word 0), then copied into
    // words `1..=r` of the slot as `SCATTER_ROWS` reads them (`(0, r)`: words `0..16`, then
    // `16..32` a face on).
    let index_tile = indices.tile(0, 0);
    let mut index_read = read(index_tile, idx, 0);
    index_read[3] = (index_tile.offset() + TILE_DATA) as u32;
    index_read[4] = (idx + TILE_DATA) as u32;
    index_read[5] = 64;
    let words = (r0 + g) as u32;
    let word0 = (idx + TILE_DATA) as u32;
    let mut index_side = vec![index_read];
    if words > 1 {
        index_side.push([
            op::COPY_WORDS,
            word0,
            word0 + 4,
            words.min(16) - 1,
            0,
            4,
            0,
            0,
        ]);
    }
    if words > 16 {
        index_side.push([op::COPY_WORDS, word0, word0 + 1024, words - 16, 0, 4, 0, 0]);
    }
    let jobs = (0..ct)
        .step_by(per_job)
        .map(|j0| {
            let j1 = (j0 + per_job).min(ct);
            let mut read_side = index_side.clone();
            for j in j0..j1 {
                let slot = stage + (j - j0) as u64 * TILE_SLOT;
                read_side.push(read(vt.tile(tr, c0 + j), slot, j - j0 + 1));
            }
            let mut write = Vec::new();
            for k in 0..g {
                let r = (r0 + k) as u32;
                write.push([
                    record::SCATTER_ROWS,
                    idx as u32,
                    r + 1,
                    dst.rows as u32,
                    (k * ct + j0) as u32,
                    (j1 - j0) as u32,
                    stage as u32,
                    half | record::scatter_rows_range(r..r + 1),
                ]);
                write.extend(dst_ref);
            }
            vec![Step::Transfer {
                what: "resident row scatter (segments)",
                depth: 1,
                batches: vec![TransferBatch {
                    read: read_side,
                    write,
                }],
            }]
        })
        .collect();
    Ok(jobs)
}

/// Tile row `tile_row` of `out` all zeros, padding too: one staged tile made
/// zero on the card (a `FILL` leaves datum `(0, 0)` and zeroes the rest; a
/// `COPY_WORDS` spreads datum `(0, 1)` over all of them) and written to each
/// tile of the row. For [`crate::session::Session::select_taps`]'s zero row,
/// where a table with whole tile rows is copied into one a row longer.
pub(crate) fn zero_tile_row_jobs(out: &DramTensor, tile_row: usize) -> Result<Vec<Job>> {
    let [rt, ct] = out.grid();
    if tile_row >= rt {
        return Err(TensorError::Shape(format!(
            "tile row {tile_row} of a tensor of {rt}"
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let zero = req.scratch("zero tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let zero = layout.addr(zero);
    let batches = (0..ct)
        .collect::<Vec<_>>()
        .chunks(128)
        .map(|js| TransferBatch {
            read: vec![
                [op::FILL, 0, fill::param(1, 1), zero as u32, 0, 0, 0, 0],
                [
                    op::COPY_WORDS,
                    (zero + TILE_DATA + 4) as u32,
                    (zero + TILE_DATA) as u32,
                    1024,
                    0,
                    4,
                    0,
                    0,
                ],
            ],
            write: js
                .iter()
                .enumerate()
                .map(|(k, &j)| {
                    let to = out.tile(tile_row, j);
                    [
                        op::WRITE,
                        to.channel().index() as u32,
                        k as u32 % tt_isa::dram::PORTS as u32,
                        (to.offset() + TILE_DATA) as u32,
                        (zero + TILE_DATA) as u32,
                        4096,
                        0,
                        0,
                    ]
                })
                .collect(),
        })
        .collect();
    Ok(vec![vec![Step::Transfer {
        what: "zero tile row",
        depth: 1,
        batches,
    }]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{BlockOperand, DramAlloc};
    use std::collections::HashMap;
    use tt_isa::dm::face_index;

    /// GDDR and one unit's L1 as bytes, and the movers' entries a segment scatter's jobs make, run
    /// over them: B's reads and word copies, then NC's records as `record::expand_writes` expands
    /// them, each index read from the L1 B left.
    #[derive(Default)]
    struct Card {
        gddr: HashMap<(u32, u64), u8>,
        l1: HashMap<u32, u8>,
    }

    impl Card {
        fn word(&self, at: u32) -> u32 {
            u32::from_le_bytes(std::array::from_fn(|i| {
                *self.l1.get(&(at + i as u32)).unwrap_or(&0xA5)
            }))
        }

        fn run(&mut self, jobs: &[Job]) -> std::result::Result<(), u32> {
            for job in jobs {
                let [Step::Transfer { batches, .. }] = &job[..] else {
                    panic!("one transfer a job: {job:?}");
                };
                for b in batches {
                    // A fresh unit's L1 for every batch: nothing carried but what B moves.
                    self.l1.clear();
                    for e in &b.read {
                        match e[0] {
                            op::READ => {
                                // A tile's header and padding hold nothing the cases set.
                                for i in 0..e[5] {
                                    let at = (e[1], e[3] as u64 + i as u64);
                                    let v = *self.gddr.get(&at).unwrap_or(&0x5a);
                                    self.l1.insert(e[4] + i, v);
                                }
                            }
                            op::COPY_WORDS => {
                                for i in 0..e[3] {
                                    let w = self.word(e[1] + i * e[4]);
                                    for (k, byte) in w.to_le_bytes().into_iter().enumerate() {
                                        self.l1.insert(e[2] + i * e[5] + k as u32, byte);
                                    }
                                }
                            }
                            other => panic!("a read entry {other:#x}"),
                        }
                    }
                    let mut at = 0;
                    while at < b.write.len() {
                        let n = record::len(b.write[at][0]);
                        let rec = &b.write[at..at + n];
                        let mut writes = Vec::new();
                        record::expand_writes(
                            rec,
                            |a| self.word(a),
                            |e| {
                                writes.push(e);
                                Ok(())
                            },
                        )?;
                        for e in writes {
                            assert_eq!(e[0], op::WRITE);
                            for i in 0..e[5] {
                                let v = self.l1[&(e[4] + i)];
                                self.gddr.insert((e[1], e[3] as u64 + i as u64), v);
                            }
                        }
                        at += n;
                    }
                }
            }
            Ok(())
        }

        fn bytes(t: &DramTensor) -> usize {
            if t.elem == Elem::BF16 {
                2
            } else {
                4
            }
        }

        /// Where element `(r, c)` of `t` lies, as its tile lays it out (`face_index`).
        fn at(t: &DramTensor, [r, c]: [usize; 2]) -> (u32, u64) {
            let range = t.tile(r / 32, c / 32);
            (
                range.channel().index() as u32,
                range.offset() + TILE_DATA + (face_index(r % 32, c % 32) * Self::bytes(t)) as u64,
            )
        }

        fn put(&mut self, t: &DramTensor, rc: [usize; 2], v: u32) {
            let (ch, off) = Self::at(t, rc);
            for (k, byte) in v.to_le_bytes().into_iter().take(Self::bytes(t)).enumerate() {
                self.gddr.insert((ch, off + k as u64), byte);
            }
        }

        fn get(&self, t: &DramTensor, rc: [usize; 2]) -> u32 {
            let (ch, off) = Self::at(t, rc);
            (0..Self::bytes(t)).fold(0, |v, k| {
                v | u32::from(self.gddr[&(ch, off + k as u64)]) << (8 * k)
            })
        }
    }

    fn datum(seed: usize, elem: Elem) -> u32 {
        let x = (seed as u32).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
        if elem == Elem::BF16 {
            x >> 16
        } else {
            x
        }
    }

    /// `dst` after a row scatter's `jobs(units)` over 32-row batches of `index`, run in the order
    /// `order` leaves them, and the host's write of the rows in index order.
    fn rows_written(
        index: &[u32],
        [rows, cols]: [usize; 2],
        repeats: Repeats,
        units: usize,
        order: impl Fn(&mut Vec<Job>),
    ) -> (usize, [Vec<u32>; 2]) {
        let n = index.len();
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let mut tensor = |r, c| DramTensor::alloc_elem(&mut alloc, r, c, Elem::I32).unwrap();
        let (dst, values, idx) = (tensor(rows, cols), tensor(n, cols), tensor(1, n));
        let mut card = Card::default();
        for r in 0..rows {
            for c in 0..cols {
                card.put(&dst, [r, c], datum(r * 7919 + c, Elem::I32));
            }
        }
        for (i, &to) in index.iter().enumerate() {
            card.put(&idx, [0, i], to);
            for c in 0..cols {
                card.put(&values, [i, c], datum(1_000_003 + i * 4099 + c, Elem::I32));
            }
        }
        let all = |card: &Card| -> Vec<u32> {
            (0..rows * cols)
                .map(|i| card.get(&dst, [i / cols, i % cols]))
                .collect()
        };
        let mut want = all(&card);
        for (i, &to) in index.iter().enumerate() {
            for c in 0..cols {
                want[to as usize * cols + c] = card.get(&values, [i, c]);
            }
        }
        let block = BlockOperand::whole(&values);
        let mut jobs = scatter_rows_jobs(&dst, &idx, block, false, repeats, units).unwrap();
        let count = jobs.len();
        order(&mut jobs);
        card.run(&jobs).unwrap();
        (count, [all(&card), want])
    }

    /// More than 32 indices under [`Repeats::Unordered`]: runs of batches over the units, at most
    /// one unit a batch, and rows named once land whatever order the units run in, neighbouring
    /// rows on different units among them. [`Repeats::LastWins`] keeps one job a column group.
    /// Control: where a row is named by two units, the order shows.
    #[test]
    fn an_unordered_row_scatter_deals_its_batches_and_no_order_shows() {
        // Rows `r` and `r + 1` are in different batches: a transposed `[32, 8]`.
        let index: Vec<u32> = (0..256).map(|i| (i % 32) * 8 + i / 32).collect();
        for (units, cols, jobs) in [(1, 2, 1), (3, 2, 3), (8, 2, 8), (120, 2, 8), (24, 70, 24)] {
            for reversed in [false, true] {
                let order = |j: &mut Vec<Job>| {
                    if reversed {
                        j.reverse();
                    }
                };
                let (got, [bits, want]) =
                    rows_written(&index, [256, cols], Repeats::Unordered, units, order);
                assert_eq!(got, jobs, "{units} units, {cols} columns");
                assert_eq!(bits, want, "{units} units, {cols} columns, {reversed}");
            }
        }
        let (kept, [bits, want]) = rows_written(&index, [256, 2], Repeats::LastWins, 120, |_| {});
        assert_eq!(kept, 1, "ordered: one unit holds a column's batches");
        assert_eq!(bits, want);
        // One row named by the first and the last batch.
        let mut twice = index;
        twice[255] = twice[0];
        let (_, [bits, want]) =
            rows_written(&twice, [256, 2], Repeats::Unordered, 8, |j| j.reverse());
        let row = twice[0] as usize * 2;
        assert_ne!(bits[row..row + 2], want[row..row + 2], "the order shows");
    }

    /// A segment scatter's case: `[rows, g S]` of `elem` written at `position` from a `[g, S]`
    /// block at `at` of a `[vr, vc]` tensor, on `units`.
    struct Case {
        elem: Elem,
        shape: [usize; 3],
        values: [usize; 2],
        at: [usize; 2],
        position: u32,
        units: usize,
    }

    /// Every element of `dst` after `c`'s jobs ran (as `forge` leaves them), and what the host's
    /// write of the row leaves.
    fn written(c: &Case, forge: impl Fn(&mut Vec<Job>)) -> std::result::Result<[Vec<u32>; 2], u32> {
        let [rows, g, width] = c.shape;
        let [vr, vc] = c.values;
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let dst = DramTensor::alloc_elem(&mut alloc, rows, g * width, c.elem).unwrap();
        let values = DramTensor::alloc_elem(&mut alloc, vr, vc, c.elem).unwrap();
        let index = DramTensor::alloc_elem(&mut alloc, 1, 1, Elem::I32).unwrap();
        let mut card = Card::default();
        for r in 0..rows.div_ceil(32) * 32 {
            for col in 0..g * width {
                card.put(&dst, [r, col], datum(r * 7919 + col, c.elem));
            }
        }
        for r in 0..vr.div_ceil(32) * 32 {
            for col in 0..vc.div_ceil(32) * 32 {
                card.put(&values, [r, col], datum(1_000_003 + r * 4099 + col, c.elem));
            }
        }
        // The index, and past it in its face-row indices no row has: only B's copies make the
        // records' indices the step's.
        for col in 0..16 {
            let v = if col == 0 { c.position } else { u32::MAX };
            card.put(&index, [0, col], v);
        }
        let block = BlockOperand {
            tensor: &values,
            at: c.at,
            dims: [g, width],
        };
        let mut jobs = scatter_row_segments_jobs(&dst, &index, block, c.units).unwrap();
        forge(&mut jobs);
        let all = |card: &Card| -> Vec<u32> {
            (0..rows * g * width)
                .map(|i| card.get(&dst, [i / (g * width), i % (g * width)]))
                .collect()
        };
        let mut want = all(&card);
        for k in 0..g {
            for col in 0..width {
                want[c.position as usize * g * width + k * width + col] =
                    card.get(&values, [c.at[0] + k, c.at[1] + col]);
            }
        }
        card.run(&jobs)?;
        Ok([all(&card), want])
    }

    fn case(
        elem: Elem,
        shape: [usize; 3],
        values: [usize; 2],
        at: [usize; 2],
        position: u32,
        units: usize,
    ) -> Case {
        Case {
            elem,
            shape,
            values,
            at,
            position,
            units,
        }
    }

    /// The segment scatter writes the row its segments make, every other datum as it was: BF16
    /// and F32, a cache's heads (`[8, 128]`, `[4, 64]`) at positions of both face-row parities and
    /// both face rows, on any units, a card's heads from inside a tile row, 32 segments.
    #[test]
    fn a_segment_scatter_writes_the_row_its_segments_make() {
        let cases = [
            case(Elem::BF16, [96, 8, 128], [8, 128], [0, 0], 37, 4),
            case(Elem::BF16, [64, 8, 128], [8, 128], [0, 0], 16, 1),
            case(Elem::BF16, [64, 4, 64], [4, 96], [0, 32], 63, 8),
            case(Elem::F32, [64, 4, 64], [4, 64], [0, 0], 0, 2),
            case(Elem::F32, [40, 3, 32], [40, 64], [36, 32], 33, 3),
            case(Elem::BF16, [32, 32, 32], [32, 32], [0, 0], 5, 1),
            case(Elem::BF16, [32, 2, 32], [32, 32], [16, 0], 31, 1),
        ];
        for c in &cases {
            let [got, want] = written(c, |_| {}).unwrap();
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing, 0,
                "{:?} {:?} at {} on {} units",
                c.elem, c.shape, c.position, c.units
            );
        }
    }

    /// The negative controls: the same jobs with every record counting all the block's indices
    /// (the record's last-index rule then writes the last segment alone), and with B's index
    /// copies taken away (the records' indices past the first are out of range: `DOMAIN`).
    #[test]
    fn a_segment_scatter_needs_its_counts_and_its_index_copies() {
        let c = case(Elem::BF16, [64, 8, 128], [8, 128], [0, 0], 37, 4);
        let all_counts = |jobs: &mut Vec<Job>| {
            for job in jobs.iter_mut() {
                let Step::Transfer { batches, .. } = &mut job[0] else {
                    unreachable!()
                };
                for e in batches[0].write.iter_mut() {
                    if e[0] == record::SCATTER_ROWS {
                        e[2] = 8;
                        e[7] &= record::SCATTER_ROWS_BF16;
                    }
                }
            }
        };
        let [got, want] = written(&c, all_counts).unwrap();
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 7 * 128, "only the last segment written");
        let no_copies = |jobs: &mut Vec<Job>| {
            for job in jobs.iter_mut() {
                let Step::Transfer { batches, .. } = &mut job[0] else {
                    unreachable!()
                };
                batches[0].read.retain(|e| e[0] != op::COPY_WORDS);
            }
        };
        assert_eq!(
            written(&c, no_copies).err(),
            Some(tt_isa::dm::error::DOMAIN)
        );
    }

    /// What it does not take is refused by name: more than one index, a segment not whole tiles,
    /// segments that do not fill the row, rows across a tile row, a block off a tile column,
    /// mixed elements.
    #[test]
    fn a_segment_scatter_refuses_what_it_does_not_take() {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let dst = DramTensor::alloc_elem(&mut alloc, 64, 256, Elem::BF16).unwrap();
        let one = DramTensor::alloc_elem(&mut alloc, 1, 1, Elem::I32).unwrap();
        let two = DramTensor::alloc_elem(&mut alloc, 2, 1, Elem::I32).unwrap();
        let v = DramTensor::alloc_elem(&mut alloc, 64, 160, Elem::BF16).unwrap();
        let f = DramTensor::alloc_elem(&mut alloc, 8, 32, Elem::F32).unwrap();
        let cases = [
            (&two, &v, [0, 0], [2, 128]),
            (&one, &v, [0, 0], [16, 16]),
            (&one, &v, [0, 0], [4, 32]),
            (&one, &v, [31, 0], [2, 128]),
            (&one, &v, [0, 16], [2, 128]),
            (&one, &f, [0, 0], [8, 32]),
        ];
        for (index, tensor, at, dims) in cases {
            let values = BlockOperand { tensor, at, dims };
            assert!(
                scatter_row_segments_jobs(&dst, index, values, 4).is_err(),
                "{dims:?} at {at:?}"
            );
        }
    }
}
