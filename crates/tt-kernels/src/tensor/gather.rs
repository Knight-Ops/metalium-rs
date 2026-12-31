//! Rows gathered from tensors into a new one.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use tt_isa::l1::SLOT_DATA;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{runs, staging, Job, Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
use super::{DramTensor, Elem};
use crate::job::{
    face_row, read_bytes, read_face_row, read_part, slot, write_face_row, write_part, Entry,
};
use crate::probe::Switch;

/// [`gather_rows`]'s source for a row it leaves as its slot held it (nothing read).
pub const GATHER_HOLE: usize = usize::MAX;

/// Whether a row gather zeroes its output's padding rows and declares them zero
/// (`docs/learnings/performance-log.md`): each edge tile's rows past the last read, as two or three
/// contiguous ranges, from a kept all-zero row ([`gather_rows`]'s `zero`), so a product whose `K`
/// is the gathered rows (attention over a stack of states, `softmax(q S^T) S`) or a reduction
/// over them finds nothing to refill (`Session::meet`'s `fill-pad list`). On (kept 2026-12-09:
/// -2.55% one card, -2.4% two); off only for gates comparing the two paths.
pub fn gather_pad_zero() -> bool {
    GATHER_PAD_ZERO.load(Ordering::Relaxed)
}

/// [`gather_pad_zero`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_gather_pad_zero(on: bool) {
    GATHER_PAD_ZERO.store(on, Ordering::Relaxed);
}

static GATHER_PAD_ZERO: AtomicBool = AtomicBool::new(true);

static PROBE_GATHER_PAD_SKIP: Switch = Switch::off();

/// A negative control for gates: [`gather_rows`] reads no zeros into its padding rows, though the
/// session still declares them zero ([`gather_pad_zero`]), so a product over the gathered rows
/// sums what the slot held. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_gather_pad_skip(on: bool) {
    PROBE_GATHER_PAD_SKIP.set(on);
}

/// The padding of a tile whose first `rows` rows are data (`0 < rows < 32`), as bytes of its slot: a
/// row is two 64-byte face-rows, 1,024 bytes apart, and a face's rows are contiguous, so rows
/// `rows..32` are the tails of two faces and, below row 16, the whole of the lower two (one range:
/// faces 2 and 3 are adjacent).
fn pad_row_ranges(rows: usize) -> Vec<Range<u32>> {
    debug_assert!(rows > 0 && rows < 32);
    let half = |h| face_row(rows, h)..face_row(rows / 16 * 16, h) + FACE;
    let mut ranges = vec![half(0), half(1)];
    if rows < 16 {
        ranges.push(face_row(16, 0)..face_row(16, 0) + 2 * FACE);
    }
    ranges
}

/// Bytes of a face: 16 rows of 16 datums.
const FACE: u32 = 1024;

/// The datums of a tile slot.
const DATUMS: Range<u32> = SLOT_DATA..SLOT_DATA + 4 * FACE;

/// The `sources` a row gather's `rows` read from, each once (a [`GATHER_HOLE`] reads none).
fn row_sources<'a>(sources: &[&'a DramTensor], rows: &[(usize, usize)]) -> Vec<&'a DramTensor> {
    let used: std::collections::BTreeSet<usize> = rows
        .iter()
        .map(|&(k, _)| k)
        .filter(|&k| k != GATHER_HOLE)
        .collect();
    used.into_iter().map(|k| sources[k]).collect()
}

/// The fewest rows a unit takes when [`gather_rows`] deals rows, not tiles: each unit in an op
/// costs it a barrier arrival.
pub const GATHER_DEAL_ROWS: usize = 4;

/// A new `[rows.len(), cols]` tensor whose row `i` is row `rows[i].1` of
/// `sources[rows[i].0]`, bit for bit: an embedding's lookup, and the rows a
/// gradient scatters, gathered on the card.
///
/// A tile's row is two 64-byte face-rows (`TILE_DATA + ((r / 16) 2 + h)
/// 1024 + (r % 16) 64`, `h` the half), each congruent to `TILE_DATA` mod 64
/// in every slot, so any source row's face-row moves straight into any
/// output row's with one 64-byte [`dm::op::READ`](tt_isa::dm::op::READ) -- the mod-64 congruence a
/// GDDR read needs (`tt_isa::dram::ALIGN`), whatever the rows. Output tiles
/// are built in staging slots (64-aligned) by B, then written out by NC, a few
/// tiles to a batch ([`Step::Transfer`]). Two read entries a row a tile
/// column, ~316 cycles each on the mover, except where the rows repeat (a broadcast, `expand`):
/// an output tile whose 32 rows are one aligned source tile's, in order, is one read of the
/// tile's data, and an output tile whose rows and column a slot of its batch already holds is
/// read not at all, that slot written again (tile rows that repeat are dealt a column at a time,
/// so a unit's batches meet their repeats). The same bytes either way. Rows past the last in the last tile row are left as the
/// slot held them: the output's padding is undefined there. So is a row whose source is
/// [`GATHER_HOLE`]: nothing is read for it. With fewer output tiles than `units`, rows are dealt
/// instead (at least [`GATHER_DEAL_ROWS`] a unit), and only the rows gathered are written: the
/// others keep what GDDR held, as undefined.
///
/// With `zero` (a `[1, cols]` tensor of `sources`' datum kind whose tiles are zero throughout,
/// padding included: `Session`'s kept zero row), the padding rows of the last tile row are zeros
/// instead ([`gather_pad_zero`]): read from `zero`'s tile in the same column as two or three
/// contiguous ranges ([`pad_row_ranges`]) -- into each edge tile's slot before it is written out,
/// or, rows dealt, into one slot a unit and written into place. Its columns' padding is still the
/// sources' (each row moved whole).
pub fn gather_rows(
    alloc: &mut DramAlloc,
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    cols: usize,
    units: usize,
    zero: Option<&DramTensor>,
) -> Result<Work> {
    let elem = check_gather(sources, rows, cols, zero)?;
    let padding = zero.and_then(|z| Padding::of(rows.len(), z));
    let stage = staging("row gather slots", GROUP)?;
    if u64::from(stage) % tt_isa::dram::ALIGN != 0 {
        return Err(TensorError::Shape(
            "row gather staging not 64-aligned".into(),
        ));
    }
    let out = DramTensor::alloc_elem(alloc, rows.len(), cols, elem)?;
    let gather = RowGather {
        sources,
        rows,
        padding,
        out: &out,
        stage,
    };
    let [ort, oct] = out.grid();
    let jobs = match ort * oct < units {
        true => gather.jobs_by_row(units),
        false => gather.jobs_by_tile(units),
    };
    let desc = gather_desc(sources, rows, gather.padding.map(|p| p.zero), &out);
    Ok(Work { out, jobs, desc })
}

/// The staging slots of a unit.
const GROUP: usize = 64;

/// Refuse sources that are not of `cols` columns and one datum kind, rows they do not have, and a zero
/// row of another shape or kind. The kind.
fn check_gather(
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    cols: usize,
    zero: Option<&DramTensor>,
) -> Result<Elem> {
    let refuse = |why: String| Err(TensorError::Shape(why));
    let Some(first) = sources.first() else {
        return refuse("a row gather with no source".into());
    };
    let elem = first.elem;
    for (k, t) in sources.iter().enumerate() {
        if t.cols != cols || t.elem != elem {
            return refuse(format!(
                "a row gather's source {k} is [{}, {}] {:?}, not [_, {cols}] {elem:?}",
                t.rows, t.cols, t.elem
            ));
        }
    }
    if rows.is_empty() || cols == 0 {
        return refuse("a row gather of nothing".into());
    }
    let has = |k: usize, r: usize| k == GATHER_HOLE || sources.get(k).is_some_and(|t| r < t.rows);
    if let Some((i, &(k, r))) = rows.iter().enumerate().find(|(_, &(k, r))| !has(k, r)) {
        return refuse(format!(
            "a row gather's row {i} names row {r} of source {k}, which has none"
        ));
    }
    if let Some(z) = zero {
        if z.cols != cols || z.elem != elem || z.rows != 1 || matches!(elem, Elem::Packed(_)) {
            return refuse(format!(
                "a row gather's zero row is [{}, {}] {:?}, not [1, {cols}] {elem:?}",
                z.rows, z.cols, z.elem
            ));
        }
    }
    Ok(elem)
}

/// The zeros of the last tile row's padding rows.
struct Padding<'a> {
    /// What they are read from.
    zero: &'a DramTensor,
    /// Where they lie in an edge tile's slot.
    parts: Vec<Range<u32>>,
}

impl<'a> Padding<'a> {
    /// That of `rows` rows, if any are padding (and the negative control does not skip them).
    fn of(rows: usize, zero: &'a DramTensor) -> Option<Self> {
        let skipped = PROBE_GATHER_PAD_SKIP.on();
        (rows % 32 != 0 && !skipped).then(|| Padding {
            zero,
            parts: pad_row_ranges(rows % 32),
        })
    }

    /// The zeros of an edge tile of column `column` read to its slot at `to`, the first of them the
    /// `turn`-th read of its list.
    fn read(&self, column: usize, turn: usize, to: u32) -> impl Iterator<Item = Entry> + '_ {
        let from = self.zero.tile(0, column);
        let parts = self.parts.iter().enumerate();
        parts.map(move |(n, part)| read_part(from, part.clone(), turn + n, to))
    }
}

/// One [`gather_rows`].
struct RowGather<'a> {
    sources: &'a [&'a DramTensor],
    /// Each output row's source, and the row of it.
    rows: &'a [(usize, usize)],
    padding: Option<Padding<'a>>,
    out: &'a DramTensor,
    /// The first of [`GROUP`] slots.
    stage: u32,
}

/// What a unit gathers of an output column where rows are dealt.
#[derive(Clone, Copy)]
enum Dealt<'a> {
    /// Output row `to`, from a source's row.
    Row { to: usize, from: (usize, usize) },
    /// The zeros of the edge tile's padding.
    Padding(&'a Padding<'a>),
}

impl RowGather<'_> {
    /// Fewer output tiles than units (a stacked product's `[heads, n]`): a tile's 32 rows on one unit
    /// would cost it 64 entries. Dealt by rows instead, a column's padding after its rows.
    fn jobs_by_row(&self, units: usize) -> Vec<Job> {
        let columns = self.out.grid()[1];
        let items: Vec<(usize, Dealt<'_>)> = (0..columns)
            .flat_map(|column| {
                let rows = self.rows.iter().enumerate();
                rows.filter(|(_, from)| from.0 != GATHER_HOLE)
                    .map(|(to, &from)| Dealt::Row { to, from })
                    .chain(self.padding.as_ref().map(Dealt::Padding))
                    .map(move |item| (column, item))
            })
            .collect();
        let per = items.len().div_ceil(units).clamp(GATHER_DEAL_ROWS, GROUP);
        let jobs = items.chunks(per).map(|items| self.rows_job(items));
        jobs.collect()
    }

    /// The job of `items`, each with its output column. A row is one read of its two face rows (1,024
    /// bytes apart in any tile, so 1,088 bytes land both where the output row's go) into a slot of its
    /// own, and two 64-byte writes into place.
    fn rows_job(&self, items: &[(usize, Dealt<'_>)]) -> Job {
        let (mut read, mut write) = (Vec::new(), Vec::new());
        // The slot the unit's zeros are read into, once: every column's are alike.
        let mut zeros: Option<u32> = None;
        for (n, &(column, item)) in items.iter().enumerate() {
            let at = slot(self.stage, n);
            match item {
                Dealt::Row { to, from: (k, r) } => {
                    let from = self.sources[k].tile(r / 32, column);
                    let both = face_row(r % 32, 0)..face_row(r % 32, 1) + 64;
                    read.push(read_bytes(from, both, n, at + face_row(to % 32, 0)));
                    let tile = self.out.tile(to / 32, column);
                    write.extend([0, 1].map(|half| {
                        let place = [to % 32, half];
                        write_face_row(at + face_row(to % 32, half), tile, place)
                    }));
                }
                Dealt::Padding(padding) => {
                    let at = *zeros.get_or_insert_with(|| {
                        read.extend(padding.read(column, 0, at));
                        at
                    });
                    let to = self.out.tile(self.out.grid()[0] - 1, column);
                    write.extend((padding.parts.iter()).map(|p| write_part(at, to, p.clone(), 0)));
                }
            }
        }
        vec![Step::Transfer {
            what: "row gather list",
            depth: 1,
            batches: vec![TransferBatch { read, write }],
        }]
    }

    /// Each output tile is built in a staging slot by B and written out by NC, a batch of tiles a
    /// credit, two batches alternating halves of the staging so NC writes one out while B reads the
    /// next ([`TileBatches`]).
    fn jobs_by_tile(&self, units: usize) -> Vec<Job> {
        let [ort, oct] = self.out.grid();
        let tile_rows: Vec<TileRow> = self.tile_rows();
        // Where tile rows repeat, a unit takes a column's tiles together, so its batches find them
        // staged; else row by row, as the output lies.
        let repeats = tile_rows.iter().enumerate().any(|(oi, r)| r.like != oi);
        let tile_at = |t: usize| match repeats {
            true => [t % ort, t / ort],
            false => [t / oct, t % oct],
        };
        runs(ort * oct, units, GROUP)
            .into_iter()
            .map(|run| {
                let mut batches = TileBatches::new(self, &tile_rows);
                run.for_each(|t| batches.push(tile_at(t)));
                vec![Step::Transfer {
                    what: "row gather list",
                    depth: 2,
                    batches: batches.finish(),
                }]
            })
            .collect()
    }

    /// The rows of output tile row `oi`.
    fn rows_of(&self, oi: usize) -> &[(usize, usize)] {
        &self.rows[oi * 32..(oi * 32 + 32).min(self.rows.len())]
    }

    /// The padding of output tile row `oi`, if it has any.
    fn padding_of(&self, oi: usize) -> Option<&Padding<'_>> {
        let edge = oi + 1 == self.out.grid()[0];
        self.padding.as_ref().filter(|_| edge)
    }

    /// What the tiles of each output tile row have in common.
    fn tile_rows(&self) -> Vec<TileRow> {
        let ort = self.out.grid()[0];
        // By a tile row's rows and whether it is the edge row.
        let mut first = std::collections::HashMap::new();
        (0..ort)
            .map(|oi| TileRow {
                like: *first.entry((self.rows_of(oi), oi + 1 == ort)).or_insert(oi),
                whole: self.whole_source(oi),
            })
            .collect()
    }

    /// The source, and its tile row, that output tile row `oi` is, if its rows are one, in order.
    fn whole_source(&self, oi: usize) -> Option<(usize, usize)> {
        let rows = self.rows_of(oi);
        let (k, r) = *rows.first()?;
        // Packed tiles are not laid out as 32-bit face rows: their tiles are never read whole here.
        let tiles = !matches!(self.out.elem, Elem::Packed(_));
        let in_order = |(n, &from): (usize, &(usize, usize))| from == (k, r + n);
        (tiles
            && rows.len() == 32
            && k != GATHER_HOLE
            && r % 32 == 0
            && rows.iter().enumerate().all(in_order))
        .then_some((k, r / 32))
    }
}

/// An output tile row of a [`RowGather`].
struct TileRow {
    /// The first of the output tile rows whose rows are alike (the same sources, and both or neither
    /// the edge tile row): every column's tiles there are the same bytes.
    like: usize,
    /// The source tile row it is a copy of ([`RowGather::whole_source`]).
    whole: Option<(usize, usize)>,
}

/// The batches of one unit's output tiles. A tile takes the cheapest of three ways to the same bytes:
/// - a slot of its batch already holds the same rows of the same tile column (a broadcast's repeated
///   tile): nothing is read, and NC writes that slot again;
/// - its 32 rows are one aligned source tile's, in order (a broadcast of whole tiles): one read of the
///   tile's data brings all 64 face rows;
/// - else a read a face row (two a row), and the edge tile's padding zeros.
struct TileBatches<'a> {
    gather: &'a RowGather<'a>,
    tile_rows: &'a [TileRow],
    done: Vec<TransferBatch>,
    /// The open batch: its two sides, and what its slots hold, `(TileRow::like, column)` in slot order.
    read: Vec<Entry>,
    write: Vec<Entry>,
    staged: Vec<(usize, usize)>,
}

impl<'a> TileBatches<'a> {
    /// A batch's sides must each fit a packet's side, and its slots half the staging.
    const SIDE: usize = TRANSFER_SIDE_MAX - 2;
    const HALF: usize = GROUP / 2;

    fn new(gather: &'a RowGather<'a>, tile_rows: &'a [TileRow]) -> Self {
        // A tile read a face row at a time, with its padding, fits a side.
        const { assert!(64 + 3 <= Self::SIDE) };
        TileBatches {
            gather,
            tile_rows,
            done: Vec::new(),
            read: Vec::new(),
            write: Vec::new(),
            staged: Vec::new(),
        }
    }

    /// Output tile `(oi, oj)` next.
    fn push(&mut self, [oi, oj]: [usize; 2]) {
        let key = (self.tile_rows[oi].like, oj);
        let held = self.staged.contains(&key);
        let reads = if held { 0 } else { self.reads(oi) };
        if !held && self.staged.len() == Self::HALF
            || self.read.len() + reads > Self::SIDE
            || self.write.len() + 1 > Self::SIDE
        {
            self.close();
        }
        let at = match self.staged.iter().position(|&s| s == key) {
            Some(n) => self.slot(n),
            None => {
                self.staged.push(key);
                let at = self.slot(self.staged.len() - 1);
                self.stage([oi, oj], at);
                at
            }
        };
        let to = self.gather.out.tile(oi, oj);
        self.write
            .push(write_part(at, to, DATUMS, self.write.len()));
    }

    /// The reads that build a tile of output tile row `oi`, at most.
    fn reads(&self, oi: usize) -> usize {
        match self.tile_rows[oi].whole {
            Some(_) => 1,
            None => {
                let padding = self.gather.padding_of(oi).map_or(0, |p| p.parts.len());
                2 * self.gather.rows_of(oi).len() + padding
            }
        }
    }

    /// Slot `n` of the open batch's half.
    fn slot(&self, n: usize) -> u32 {
        slot(self.gather.stage, self.done.len() % 2 * Self::HALF + n)
    }

    /// Build output tile `(oi, oj)` in the slot at `at`.
    fn stage(&mut self, [oi, oj]: [usize; 2], at: u32) {
        let sources = self.gather.sources;
        if let Some((k, tile_row)) = self.tile_rows[oi].whole {
            let from = sources[k].tile(tile_row, oj);
            self.read.push(read_part(from, DATUMS, self.read.len(), at));
            return;
        }
        for (to, &(k, r)) in self.gather.rows_of(oi).iter().enumerate() {
            if k == GATHER_HOLE {
                continue;
            }
            let from = sources[k].tile(r / 32, oj);
            for half in 0..2 {
                let turn = self.read.len();
                let to = at + face_row(to, half);
                self.read
                    .push(read_face_row(from, [r % 32, half], turn, to));
            }
        }
        if let Some(padding) = self.gather.padding_of(oi) {
            self.read.extend(padding.read(oj, self.read.len(), at));
        }
    }

    fn close(&mut self) {
        self.done.push(TransferBatch {
            read: std::mem::take(&mut self.read),
            write: std::mem::take(&mut self.write),
        });
        self.staged.clear();
    }

    fn finish(mut self) -> Vec<TransferBatch> {
        if !self.write.is_empty() {
            self.close();
        }
        self.done
    }
}

/// A row gather's node: the sources its rows read, and the zero row its padding is read from.
fn gather_desc(
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    zero: Option<&DramTensor>,
    out: &DramTensor,
) -> crate::graph::OpDesc {
    let mut inputs = row_sources(sources, rows);
    if let Some(z) = zero {
        if !inputs.iter().any(|t| t.placement == z.placement) {
            inputs.push(z);
        }
    }
    crate::graph::OpDesc::new("gather_rows", inputs, [out])
}
