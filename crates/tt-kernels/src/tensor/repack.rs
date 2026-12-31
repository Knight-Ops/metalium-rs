//! Datums rearranged on the card: any map of elements, repeated columns, a folded row.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use tt_isa::dm::{face_index, fill as fill_param, op, words, TILE_DATA, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::row_twins::packed_twin_writes;
use super::work::{scratch, Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
use super::{DramTensor, Elem};
use crate::job::{read_part, slot, write_run, Entry};

#[cfg(test)]
mod tests;

/// Repack logical elements on the card, preserving every bit. `sources`
/// names a source coordinate for each output element in row-major order.
/// Only address metadata is built on the host; B copies words after aligned
/// tile reads and NC writes complete output tiles. Large maps are split into
/// ordered transfer batches, reloading the partially assembled output tile.
///
/// With `twin` (a one-row result's packed twin, [`packed_row_tensor`]'s `[cols / 32, 32]` F32),
/// each output tile's last batch also writes the tile's data row into it, from the slot its own
/// `WRITE_RUN` writes out ([`packed_twin_writes`]): a product's packed `A` then reads the row with
/// no packing op (`docs/learnings/performance-log.md`).
pub fn repack(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    sources: &[[usize; 2]],
    [rows, cols]: [usize; 2],
    twin: Option<&DramTensor>,
) -> Result<Work> {
    let mapping: Vec<_> = sources.iter().copied().map(|at| (0, at)).collect();
    repack_many(alloc, &[t], &mapping, [rows, cols], twin)
}

/// The source tiles a [`repack_many`] batch reads before it copies: their reads are in flight
/// together.
const REPACK_SLOTS: usize = 32;

/// Whether element-wise ops take column-block operands (`docs/learnings/performance-log.md`): an
/// element-wise graph reads `x.reshape([.., k, w]) (op) s.reshape([.., k, 1])` as one op over `x`
/// as it lies, `s` spread ([`spread_cols`]), and a one-row routed product reads its `A`'s packed
/// twin where it has one. On, kept on 2026-12-09 (-3.18% one card, -3.46% two); off only through
/// [`set_column_blocks`], for gates comparing against the old path (the reshapes copy, the product
/// packs its `A`).
pub fn column_blocks() -> bool {
    COLUMN_BLOCKS.load(Ordering::Relaxed)
}

/// [`column_blocks`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_column_blocks(on: bool) {
    COLUMN_BLOCKS.store(on, Ordering::Relaxed);
}

static COLUMN_BLOCKS: AtomicBool = AtomicBool::new(true);

/// Whether every one-row result writes its packed twin (`docs/learnings/performance-log.md`;
/// on): a native repack's one-row result ([`repack_many`]), a reducing chain's one-row
/// result (its twin sized by the result's rows, not its operand's), and, in a capture, a product's
/// one-row `A` that the capture neither made nor wrote (a constant: its pack made once, outside the
/// capture, and kept as the operand's twin). On; [`set_row_twins`] turns it off for gates
/// comparing the old path (a `pack_row` before each such product).
pub fn row_twins() -> bool {
    ROW_TWINS.load(Ordering::Relaxed)
}

/// [`row_twins`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_row_twins(on: bool) {
    ROW_TWINS.store(on, Ordering::Relaxed);
}

static ROW_TWINS: AtomicBool = AtomicBool::new(true);

pub(super) static PROBE_TWIN_ROW_SHIFT: AtomicBool = AtomicBool::new(false);

/// A negative control for gates: every [`packed_twin_writes`] takes its tile's data from the face
/// row after the one that holds it (row 1, not row 0), so a twin's reader reads another row.
/// **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_twin_row_shift(on: bool) {
    PROBE_TWIN_ROW_SHIFT.store(on, Ordering::Relaxed);
}

static PROBE_SPREAD_ROTATED: AtomicBool = AtomicBool::new(false);

/// A negative control for gates: [`spread_cols`] gives block `j` the column of block
/// `(j + 1) % k`. Dev-facing.
#[doc(hidden)]
pub fn probe_spread_rotated(on: bool) {
    PROBE_SPREAD_ROTATED.store(on, Ordering::Relaxed);
}

/// `t` (`[rows, k]`, 32-bit) laid out as a column-block operand (`tile_op::Dim::Blocks`,
/// `tile_op::eltwise_spread`): `[ceil(rows / 32) k 32, 32]`, its tile `i k + j` holding, in every
/// datum of its row `r`, `t`'s datum `(32 i + r, j)` -- the value row `32 i + r` takes over block
/// `j` of a `[rows, k by 32]` tensor, a tile of it beside each of that block's `by` tiles. Rows
/// past `t`'s are left undefined. A job an output tile: the source tile read, then two copies a
/// row (`op::COPY_WORDS` with a source stride of 0: a face row of 16 datums from one), the tile
/// written. Data movement only, bit for bit.
pub fn spread_cols(alloc: &mut DramAlloc, t: &DramTensor) -> Result<Work> {
    if t.rows == 0 || t.cols == 0 || !matches!(t.elem, Elem::F32 | Elem::I32) {
        return Err(TensorError::Shape(format!(
            "a column spread of [{}, {}] {:?}: 32-bit datums",
            t.rows, t.cols, t.elem
        )));
    }
    let tiles = [
        ("column spread source tile", 1),
        ("column spread destination tile", 1),
    ];
    let [input, output] = scratch(crate::l1::arena(), tiles)?;
    let (k, rt) = (t.cols, t.rows.div_ceil(32));
    let out = DramTensor::alloc_elem(alloc, rt * k * 32, 32, t.elem)?;
    let rotated = PROBE_SPREAD_ROTATED.load(Ordering::Relaxed);
    let mut jobs = Vec::new();
    for i in 0..rt {
        for j in 0..k {
            let col = if rotated { (j + 1) % k } else { j };
            let src = t.tile(i, col / 32);
            let mut read = vec![read_part(src, 0..TILE_SLOT, 0, input)];
            for r in 0..32.min(t.rows - i * 32) {
                let from = input + TILE_DATA + 4 * face_index(r, col % 32) as u64;
                for half in 0..2 {
                    let to = output + TILE_DATA + 4 * face_index(r, 16 * half) as u64;
                    read.push(
                        words::L1Copy {
                            op: words::CopyOp::Words,
                            src: from as u32,
                            dst: to as u32,
                            count: 16,
                            src_stride: 0,
                            dst_stride: 4,
                            reps: 0,
                            steps: words::RepSteps::NONE,
                        }
                        .encode(),
                    );
                }
            }
            let tile = i * k + j;
            let write = write_run(output, &out.tensor_ref(), tile..tile + 1);
            jobs.push(vec![Step::transfer("column spread", read, write)]);
        }
    }
    let desc = crate::graph::OpDesc::new("spread_cols", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A `[1, n]` row of 32-bit datums `t` laid out `[rows, cols]` row-major (`cols` a multiple of 32,
/// `rows` the fewest that hold `n`), the positions past `n` set to `fill`'s bits: a wide row's
/// tiles, which hold one row of 32 each, folded into tiles that hold 32 (a 200,058-token
/// vocabulary's logits are 6,252 tiles as a row, 224 folded). Built from the geometry alone, a
/// batch an output tile: its 32 rows' source tiles read (each row is one source tile's first row,
/// two face rows of 64 bytes) into [`REPACK_SLOTS`] slots, then two copies a row; a tile holding
/// a position past `n` filled first (`op::FILL`, then a word copied into the one datum it skips).
/// Where [`repack`] builds a source an element (host work by the element, ~11 ms for 200k), this
/// builds a few entries a row. Bit for bit.
pub fn fold_row(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    [rows, cols]: [usize; 2],
    fill: u32,
) -> Result<Work> {
    let n = t.cols;
    if t.rows != 1
        || n == 0
        || cols == 0
        || cols % 32 != 0
        || rows != n.div_ceil(cols)
        || !matches!(t.elem, Elem::F32 | Elem::I32)
    {
        return Err(TensorError::Shape(format!(
            "a row fold of [{}, {}] {:?} into [{rows}, {cols}]: a 32-bit row, 32-column multiples, \
             the fewest rows that hold it",
            t.rows, t.cols, t.elem
        )));
    }
    let tiles = [
        ("row fold source tiles", REPACK_SLOTS),
        ("row fold destination tile", 1),
    ];
    let [input, output] = scratch(crate::l1::arena(), tiles)?;
    let out = DramTensor::alloc_elem(alloc, rows, cols, t.elem)?;
    let [rt, ct] = out.grid();
    let jobs = (0..rt * ct)
        .map(|tile| {
            let read = folded_tile(
                t,
                [rows, cols],
                fill,
                [tile / ct, tile % ct],
                [input, output],
            );
            let write = write_run(output, &out.tensor_ref(), tile..tile + 1);
            vec![Step::transfer("row fold", read, write)]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("fold_row", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The entries that make output tile `[i, j]` of a [`fold_row`] of `t` into `[rows, cols]` at `output`,
/// its source tiles read to the slots from `input`: every read, then the copies.
fn folded_tile(
    t: &DramTensor,
    [rows, cols]: [usize; 2],
    fill: u32,
    [i, j]: [usize; 2],
    [input, output]: [u64; 2],
) -> Vec<Entry> {
    let n = t.cols;
    // The place of datum `(r, c)` in a tile slot.
    let datum = |r, c| TILE_DATA + 4 * face_index(r, c) as u64;
    let copy = |src: u64, dst: u64, count: usize| {
        let (src, dst) = (src as u32, dst as u32);
        words::L1Copy {
            op: words::CopyOp::Words,
            src,
            dst,
            count: count as u32,
            src_stride: 4,
            dst_stride: 4,
            reps: 0,
            steps: words::RepSteps::NONE,
        }
        .encode()
    };
    let (mut read, mut copies) = (Vec::new(), Vec::new());
    // Positions past `n` in this tile's logical rows: filled before the copies land.
    let last = (i * 32 + 31).min(rows - 1);
    if (last * cols + j * 32 + 32) > n {
        let but_one = fill_param::param(1, 1);
        copies.push(
            words::Fill {
                op: words::FillOp::Words,
                value: fill,
                valid: but_one,
                dst: output as u32,
            }
            .encode(),
        );
        copies.push(copy(output + datum(0, 1), output + TILE_DATA, 1));
    }
    for r in 0..32.min(rows - i * 32) {
        let start = (i * 32 + r) * cols + j * 32;
        if start >= n {
            break;
        }
        let count = 32.min(n - start);
        // A slot a row: 32 rows, [`REPACK_SLOTS`] slots.
        let at = slot(input, r);
        let src = t.tile(0, start / 32);
        // The source's first row: face 0's row 0 (16 words), face 1's row 0 (16 more).
        for (face_col, words) in [(0, count.min(16)), (16, count.saturating_sub(16))] {
            if words == 0 {
                continue;
            }
            let from = datum(0, face_col);
            let span = aligned(from..from + 4 * words as u64);
            read.push(read_part(src, span, 0, at));
            copies.push(copy(at + from, output + datum(r, face_col), words));
        }
    }
    read.append(&mut copies);
    read
}

/// The least span that holds `bytes` and may be read from GDDR.
fn aligned(bytes: std::ops::Range<u64>) -> std::ops::Range<u64> {
    let align = tt_isa::dram::ALIGN;
    bytes.start / align * align..bytes.end.next_multiple_of(align)
}

/// One `COPY_WORDS` (`width` 4) or `COPY_HALFWORDS` (2) of a repack, its addresses in bytes
/// from the source slot's and the output slot's data: `count` datums `src_stride` /
/// `dst_stride` apart, repeated `reps` times, each `src_rep` / `dst_rep` past the one before
/// (`tt_isa::dm::op::COPY_WORDS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WordCopy {
    width: u32,
    src: u32,
    dst: u32,
    count: u32,
    src_stride: u32,
    dst_stride: u32,
    reps: u32,
    src_rep: u32,
    dst_rep: u32,
}

impl WordCopy {
    /// The source bytes it reads, as a range from the slot's data.
    pub(crate) fn src_span(&self) -> [u64; 2] {
        let last = u64::from(self.reps - 1) * u64::from(self.src_rep)
            + u64::from(self.count - 1) * u64::from(self.src_stride);
        [
            u64::from(self.src),
            u64::from(self.src) + last + u64::from(self.width),
        ]
    }

    /// Its entry, from the source slot's data at `src` to the output slot's at `dst`.
    pub(crate) fn entry(&self, src: u32, dst: u32) -> Entry {
        let (reps, steps) = if self.reps == 1 {
            (0, words::RepSteps::NONE)
        } else {
            (
                self.reps,
                words::RepSteps {
                    src: self.src_rep as u16,
                    dst: self.dst_rep as u16,
                },
            )
        };
        words::L1Copy {
            op: if self.width == 2 {
                words::CopyOp::Halfwords
            } else {
                words::CopyOp::Words
            },
            src: src + self.src,
            dst: dst + self.dst,
            count: self.count,
            src_stride: self.src_stride,
            dst_stride: self.dst_stride,
            reps,
            steps,
        }
        .encode()
    }

    /// The `(source datum, destination datum)` pairs it copies, in order.
    #[cfg(test)]
    fn words(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.reps).flat_map(move |r| {
            (0..self.count).map(move |n| {
                (
                    (self.src + r * self.src_rep + n * self.src_stride) / self.width,
                    (self.dst + r * self.dst_rep + n * self.dst_stride) / self.width,
                )
            })
        })
    }
}

/// A repack's runs of consecutive datums of `width` bytes, `(source datum, destination datum,
/// count)` in the order they are copied, as the fewest copies a greedy pass finds, the datums and
/// their order kept: single words a constant step apart on both sides become one strided copy,
/// and copies of one shape a constant step apart become one repeated copy (steps under 64 KiB,
/// the destination's moving forward).
pub(crate) fn fold_copies(runs: &[(usize, usize, usize)], width: u32) -> Vec<WordCopy> {
    let plain = |(src, dst, count): (usize, usize, usize)| WordCopy {
        width,
        src: width * src as u32,
        dst: width * dst as u32,
        count: count as u32,
        src_stride: width,
        dst_stride: width,
        reps: 1,
        src_rep: 0,
        dst_rep: 0,
    };
    // Whether the last copy is single words gathered by step (so a next word may extend it).
    let mut strided: Vec<WordCopy> = Vec::with_capacity(runs.len());
    let mut open = false;
    for &run in runs {
        let c = plain(run);
        if c.count == 1 {
            let step = |a: u32, b: u32| b.checked_sub(a).filter(|&d| d > 0);
            if let Some(last) = strided.last_mut() {
                let end = (
                    last.src + (last.count - 1) * last.src_stride,
                    last.dst + (last.count - 1) * last.dst_stride,
                );
                if let (Some(ds), Some(dd)) = (step(end.0, c.src), step(end.1, c.dst)) {
                    if last.count == 1 {
                        *last = WordCopy {
                            count: 2,
                            src_stride: ds,
                            dst_stride: dd,
                            ..*last
                        };
                        open = true;
                        continue;
                    }
                    if open && last.count < 1024 && (ds, dd) == (last.src_stride, last.dst_stride) {
                        last.count += 1;
                        continue;
                    }
                }
            }
        }
        open = false;
        strided.push(c);
    }
    let mut out: Vec<WordCopy> = Vec::with_capacity(strided.len());
    for c in strided {
        if let Some(last) = out.last_mut() {
            let shape = |w: &WordCopy| (w.count, w.src_stride, w.dst_stride);
            if shape(last) == shape(&c) && last.reps < op::COPY_REPS_MAX {
                let at = (
                    last.src + (last.reps - 1) * last.src_rep,
                    last.dst + (last.reps - 1) * last.dst_rep,
                );
                let (ds, dd) = (c.src.wrapping_sub(at.0), c.dst.wrapping_sub(at.1));
                let fits = c.src >= at.0 && c.dst > at.1 && ds <= 0xffff && dd <= 0xffff;
                if fits && (last.reps == 1 || (ds, dd) == (last.src_rep, last.dst_rep)) {
                    *last = WordCopy {
                        reps: last.reps + 1,
                        src_rep: ds,
                        dst_rep: dd,
                        ..*last
                    };
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

/// The source tile `(input, tile row, tile column)` whose datums output tile `(i, j)` of `[rows,
/// cols]` takes each at its own place, where `source` (an output datum's input and `[row, column]`
/// there) says so of all 1,024: that tile moves as it lies, no datum copied by itself.
pub(crate) fn whole_source_tile(
    source: impl Fn(usize) -> Option<(usize, [usize; 2])>,
    [rows, cols]: [usize; 2],
    [i, j]: [usize; 2],
) -> Option<(usize, [usize; 2])> {
    if (i + 1) * 32 > rows || (j + 1) * 32 > cols {
        return None;
    }
    let first @ (input, [r0, c0]) = source(i * 32 * cols + j * 32)?;
    let whole = r0 % 32 == 0
        && c0 % 32 == 0
        && (0..1024).all(|k| {
            let (r, c) = (k / 32, k % 32);
            source((i * 32 + r) * cols + j * 32 + c) == Some((first.0, [r0 + r, c0 + c]))
        });
    whole.then_some((input, [r0 / 32, c0 / 32]))
}

/// Assemble raw datums from multiple resident tensors using static geometry.
///
/// An output tile that is one source tile is read and written, its datums not copied one by one.
/// With `twin`, a one-row F32 result's packed twin is written as [`repack`] describes.
pub fn repack_many(
    alloc: &mut DramAlloc,
    inputs: &[&DramTensor],
    sources: &[(usize, [usize; 2])],
    [rows, cols]: [usize; 2],
    twin: Option<&DramTensor>,
) -> Result<Work> {
    check_repack(inputs, sources, [rows, cols], twin)?;
    let tiles = [
        ("repack source tiles", REPACK_SLOTS),
        ("repack destination tile", 1),
    ];
    let [input, output] = scratch(crate::l1::arena(), tiles)?;
    let out = DramTensor::alloc_elem(alloc, rows, cols, inputs[0].elem)?;
    let repack = Repack {
        inputs,
        sources,
        out: &out,
        input,
        output,
    };
    let [rt, ct] = out.grid();
    let mut jobs = Vec::with_capacity(rt * ct);
    let mut rereads = false;
    for at in (0..rt * ct).map(|t| [t / ct, t % ct]) {
        if let Some(moved) = repack.moved_tile(at) {
            jobs.push(vec![moved]);
            continue;
        }
        let mut batches = repack.assembled_tile(at);
        rereads |= batches.len() > 1;
        // The tile is whole after its last batch: its data row (row 0, the result one row)
        // goes to the twin from the slot that batch writes out.
        if let (Some(twin), Some(last)) = (twin, batches.last_mut()) {
            last.write
                .extend(packed_twin_writes(twin, at[1], 1, output));
        }
        jobs.push(vec![Step::Transfer {
            what: "native repack",
            depth: 1,
            batches,
        }]);
    }
    // The inputs a source names, each once.
    let used: BTreeSet<usize> = sources.iter().map(|&(i, _)| i).collect();
    let mut desc = crate::graph::OpDesc::new("repack", used.into_iter().map(|i| inputs[i]), [&out]);
    if rereads {
        desc = desc.reading(&out);
    }
    if let Some(twin) = twin {
        desc = desc.writing(twin);
    }
    Ok(Work { out, jobs, desc })
}

/// Refuse a map that does not name a datum of `inputs`, all of one kind, for each of `[rows, cols]`,
/// and a twin that is not the result's.
fn check_repack(
    inputs: &[&DramTensor],
    sources: &[(usize, [usize; 2])],
    [rows, cols]: [usize; 2],
    twin: Option<&DramTensor>,
) -> Result<()> {
    let t = inputs
        .first()
        .ok_or_else(|| TensorError::Shape("repack has no inputs".into()))?;
    let named = |&(i, [r, c]): &(usize, [usize; 2])| {
        inputs.get(i).is_some_and(|x| r < x.rows && c < x.cols)
    };
    if inputs.iter().any(|x| x.elem != t.elem)
        || rows == 0
        || cols == 0
        || rows.checked_mul(cols) != Some(sources.len())
        || !sources.iter().all(named)
    {
        return Err(TensorError::Shape("invalid native repack mapping".into()));
    }
    let Some(twin) = twin else {
        return Ok(());
    };
    if rows != 1
        || cols % 32 != 0
        || t.elem != Elem::F32
        || twin.elem != Elem::F32
        || [twin.rows, twin.cols] != [cols / 32, 32]
    {
        return Err(TensorError::Shape(format!(
            "a packed twin [{}, {}] {:?} for a [{rows}, {cols}] {:?} repack: one F32 row of \
             whole tiles",
            twin.rows, twin.cols, twin.elem, t.elem
        )));
    }
    Ok(())
}

/// One [`repack_many`].
struct Repack<'a> {
    inputs: &'a [&'a DramTensor],
    /// Each output datum's input, and `[row, column]` of it, row-major.
    sources: &'a [(usize, [usize; 2])],
    out: &'a DramTensor,
    /// The [`REPACK_SLOTS`] slots source tiles are read into.
    input: u64,
    /// The slot an output tile is assembled in.
    output: u64,
}

impl Repack<'_> {
    /// Output tile `at`, if it is one source tile ([`whole_source_tile`]): read and written as it lies.
    fn moved_tile(&self, at: [usize; 2]) -> Option<Step> {
        let dims = [self.out.rows, self.out.cols];
        let source = |n: usize| Some(self.sources[n]);
        let (input, [i, j]) = whole_source_tile(source, dims, at)?;
        let read = read_part(self.inputs[input].tile(i, j), 0..TILE_SLOT, 0, self.output);
        Some(Step::transfer("native repack", vec![read], self.write(at)))
    }

    /// The assembled tile written out as output tile `[i, j]`.
    fn write(&self, [i, j]: [usize; 2]) -> [Entry; 3] {
        let tile = i * self.out.grid()[1] + j;
        write_run(self.output, &self.out.tensor_ref(), tile..tile + 1)
    }

    /// The batches that assemble output tile `at` datum by datum.
    ///
    /// A batch reads its source tiles into slots of their own, all of them before any copy
    /// (B waits for the preceding reads before a `COPY_WORDS`, so the reads are in flight
    /// together), then copies their words in the order one slot would have. One that follows
    /// another first reloads the tile the one before wrote.
    fn assembled_tile(&self, at: [usize; 2]) -> Vec<TransferBatch> {
        let mut batches = Vec::new();
        let (mut reads, mut copies) = (Vec::<Entry>::new(), Vec::<Entry>::new());
        let write = self.write(at);
        let batch = |reads: &mut Vec<Entry>, copies: &mut Vec<Entry>| {
            let mut read = std::mem::take(reads);
            read.append(copies);
            TransferBatch {
                read,
                write: write.to_vec(),
            }
        };
        for ((input, tile), words) in self.words_by_source(at) {
            let t = self.inputs[input];
            let ct = t.grid()[1];
            let src = t.tile(tile / ct, tile % ct);
            let folded = fold_copies(&consecutive(words), 4);
            // A tile whose copies do not fit one batch is read again for each part.
            for part in folded.chunks(TRANSFER_SIDE_MAX - 2) {
                if reads.len() == REPACK_SLOTS
                    || 1 + reads.len() + 1 + copies.len() + part.len() > TRANSFER_SIDE_MAX
                {
                    batches.push(batch(&mut reads, &mut copies));
                    let [i, j] = at;
                    let written = self.out.tile(i, j);
                    reads.push(read_part(written, 0..TILE_SLOT, 0, self.output));
                }
                let to = slot(self.input, reads.len());
                // Only the 64-byte span of the slot that holds the part's words (a decode row's
                // two face rows are 1,152 bytes of 4,160): a unit's reads are bound by its own
                // stream (~7 GB/s), not by their count. Slot offsets on both sides, so the read
                // keeps the C64 congruence.
                let (lo, hi) = part.iter().fold((u64::MAX, 0), |(lo, hi), c| {
                    let [from, to] = c.src_span();
                    (lo.min(TILE_DATA + from), hi.max(TILE_DATA + to))
                });
                let span = aligned(lo..hi);
                reads.push(read_part(src, span.start..span.end.min(TILE_SLOT), 0, to));
                let [from, to] = [to, self.output].map(|slot| (slot + TILE_DATA) as u32);
                copies.extend(part.iter().map(|c| c.entry(from, to)));
            }
        }
        batches.push(batch(&mut reads, &mut copies));
        batches
    }

    /// By source tile, the input and its tile's number, the datums output tile `[i, j]` takes of it:
    /// `(place there, place here)`.
    fn words_by_source(&self, [i, j]: [usize; 2]) -> BTreeMap<(usize, usize), Vec<(usize, usize)>> {
        let [rows, cols] = [self.out.rows, self.out.cols];
        let mut tiles = BTreeMap::<_, Vec<_>>::new();
        for r in 0..32.min(rows - i * 32) {
            for c in 0..32.min(cols - j * 32) {
                let (input, [sr, sc]) = self.sources[(i * 32 + r) * cols + j * 32 + c];
                let tile = sr / 32 * self.inputs[input].grid()[1] + sc / 32;
                tiles
                    .entry((input, tile))
                    .or_default()
                    .push((face_index(sr % 32, sc % 32), face_index(r, c)));
            }
        }
        tiles
    }
}

/// `words`, `(from, to)`, by source, as runs of consecutive ones `(from, to, count)`: they commonly
/// cover a face row. No tile-coherent logical view is assumed.
fn consecutive(mut words: Vec<(usize, usize)>) -> Vec<(usize, usize, usize)> {
    words.sort_unstable();
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (from, to) in words {
        match runs.last_mut() {
            Some((f, t, count)) if (*f + *count, *t + *count) == (from, to) => *count += 1,
            _ => runs.push((from, to, 1)),
        }
    }
    runs
}
