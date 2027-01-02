//! What the builders of ops with several kernels a job write alike: the lists around the kernels, the
//! entries that move whole tiles and single rows between GDDR and a job's L1 slots, and jobs dealt to
//! units in rounds.

use std::ops::Range;

use tt_isa::dm::record::{GatherFlags, GatherWord, TensorRef};
use tt_isa::dm::{record, words};
use tt_isa::dram::DramRange;
use tt_isa::format::TileFormat;
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};
use tt_isa::tile::L1Format;

use crate::code::Programs;
use crate::l1::Requirements;
use crate::matmul::{ResidentBlock, SrcRoute};
use crate::runtime::SemaphoreInit;
use crate::tensor::{block_ref, DramTensor, Job, Result, Step, TensorError};

/// One entry of a data-mover list, or one of a record's.
pub(crate) type Entry = [u32; 8];

/// An entry that only waits for what its list moved before it: alone, a list that does nothing. No list
/// is empty.
pub(crate) const IDLE: Entry = words::Wait::MOVES.encode();

/// What an op's lists are called ([`Step::List`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ListNames {
    pub(crate) reads: &'static str,
    pub(crate) writes: &'static str,
}

/// `kernels` in order at the end of `job`, the first after `reads` and the last before `writes`. Every
/// kernel has a list on both sides, the ones between two kernels empty: a block of a job is a gather, a
/// kernel and a scatter.
pub(crate) fn push_block(
    job: &mut Job,
    names: ListNames,
    reads: Vec<Entry>,
    kernels: impl ExactSizeIterator<Item = Step>,
    writes: Vec<Entry>,
) {
    let last = kernels.len() - 1;
    let (mut reads, mut writes) = (Some(reads), Some(writes));
    job.reserve(3 * kernels.len());
    for (i, kernel) in kernels.enumerate() {
        job.push(Step::List {
            what: names.reads,
            entries: reads.take().unwrap_or_default(),
        });
        job.push(kernel);
        let writes = if i == last { writes.take() } else { None };
        job.push(Step::List {
            what: names.writes,
            entries: writes.unwrap_or_default(),
        });
    }
}

/// One chunk at the end of `job`, whose kernels run in halves by turns: `programs`, on the semaphores that
/// start as `init` says, after `reads` and before `writes`.
pub(crate) fn push_chunk(
    job: &mut Job,
    names: ListNames,
    reads: Vec<Entry>,
    (programs, init): (Programs, &[SemaphoreInit]),
    writes: Vec<Entry>,
) {
    let half = Some((job.len() / 3 % 2) as u8);
    let kernel = Step::kernel(programs, init.to_vec(), half);
    push_block(job, names, reads, std::iter::once(kernel), writes);
}

/// `lists[n]`, jobs that run in order on one unit, laid so that they run on unit `n % units`: the session
/// gives job `j` to unit `j % units`, so each round has a job a unit, empty where a unit has fewer. A
/// job may have with it what its op knows of it.
pub(crate) fn in_rounds<J: Default + Clone>(lists: Vec<Vec<J>>, units: usize) -> Vec<J> {
    let units = units.max(1);
    let mut per_unit = vec![Vec::new(); units];
    for (n, jobs) in lists.into_iter().enumerate() {
        per_unit[n % units].extend(jobs);
    }
    let depth = per_unit.iter().map(Vec::len).max().unwrap_or(0);
    let mut laid = vec![J::default(); depth * units];
    for (u, jobs) in per_unit.into_iter().enumerate() {
        for (r, job) in jobs.into_iter().enumerate() {
            laid[r * units + u] = job;
        }
    }
    laid
}

/// Where the L1 `regions` of a kernel of B's and NC's alone start, each `(name, bytes)`. `what` is whose
/// they are, as an error says it. The mover does not check that the slots a row record names
/// (`record::SELECT_ROWS`, `record::SCATTER_ROWS`) are in the data arena: they come from here, and here
/// they are checked.
pub(crate) fn transfer_scratch<const N: usize>(
    what: &str,
    regions: [(&'static str, u64); N],
) -> Result<[u32; N]> {
    let mut req = Requirements::new(1);
    let bufs = regions.map(|(name, bytes)| req.scratch(name, bytes, tt_isa::dram::ALIGN, 0..1));
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let at = bufs.map(|buf| layout.addr(buf));
    let inside = |(&at, (_, bytes)): (&u32, (_, u64))| tt_isa::l1::DATA.contains(at.into(), bytes);
    if !at.iter().zip(regions).all(inside) {
        return Err(TensorError::Shape(format!(
            "{what} slots are outside the data arena"
        )));
    }
    Ok(at)
}

/// The L1 address of the `n`-th tile slot ([`SLOT_BYTES`]) from `base`.
pub(crate) fn slot(base: u32, n: usize) -> u32 {
    base + n as u32 * SLOT_BYTES
}

/// The tiles `run` of `t`, whose rows are `ct` tiles, read to consecutive slots from `to`.
pub(crate) fn read_run(t: &TensorRef, run: Range<usize>, ct: usize, to: u32) -> [Entry; 3] {
    let (first, count) = (run.start as u32, run.len() as u32);
    let [t0, t1] = t.encode();
    let head = record::ReadRun {
        first,
        count,
        at: to,
        flags: record::ReadRunFlags::empty(),
        ct: ct as u32,
        rt: 0,
    }
    .encode();
    [head, t0, t1]
}

/// The tiles of rows `rows` of `t`'s transpose, `terms` a row, read as they lie in `t` to consecutive
/// slots from `to`: tile `(i, k)` of the transpose is `t`'s `(k, i)`.
pub(crate) fn read_turned(t: &TensorRef, rows: Range<usize>, terms: usize, to: u32) -> [Entry; 3] {
    let [t0, t1] = t.encode();
    let head = record::ReadRun {
        first: (rows.start * terms) as u32,
        count: (rows.len() * terms) as u32,
        at: to,
        flags: record::ReadRunFlags::COLUMN_MAJOR,
        ct: t.ct,
        rt: terms as u32,
    }
    .encode();
    [head, t0, t1]
}

/// Consecutive slots from `from` written to the tiles `run` of `t`.
pub(crate) fn write_run(from: u32, t: &TensorRef, run: Range<usize>) -> [Entry; 3] {
    let (first, count) = (run.start as u32, run.len() as u32);
    let [t0, t1] = t.encode();
    let head = record::WriteRun {
        first,
        count,
        at: from,
        ct: 0,
    }
    .encode();
    [head, t0, t1]
}

/// The tiles of the block of `extent` at `at` of `t`, row-major, read to consecutive slots from `to`.
/// `what` names the block where it is refused.
pub(crate) fn read_tiles(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    to: u32,
    what: &str,
) -> Result<[Entry; 3]> {
    let [rows, cols] = extent.map(|x| x.div_ceil(32));
    let block = block_ref(t, at, extent, what)?;
    Ok(read_run(&block, 0..rows * cols, cols, to))
}

/// Every datum of a slot zero. A fill leaves a datum at least: the one beside it is copied there.
pub(crate) fn slot_of_zeros(dst: u32) -> [Entry; 2] {
    let fill = words::Fill {
        op: words::FillOp::Words,
        value: 0,
        valid: tt_isa::dm::fill::param(1, 1),
        dst,
    };
    let first = words::L1Copy {
        op: words::CopyOp::Words,
        src: dst + SLOT_DATA + 4,
        dst: dst + SLOT_DATA,
        count: 1,
        src_stride: 4,
        dst_stride: 4,
        reps: 0,
        steps: words::RepSteps::NONE,
    };
    [fill.encode(), first.encode()]
}

/// Consecutive slots from `from` written to the tiles of the block of `extent` at `at` of `t`: one tile
/// row, or whole tile rows as wide as `t`. A write names no width, so a block of several tile rows
/// narrower than `t` is a run a tile row.
pub(crate) fn write_tiles(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    from: u32,
    what: &str,
) -> Result<[Entry; 3]> {
    let count = extent[0].div_ceil(32) * extent[1].div_ceil(32);
    Ok(write_run(from, &block_ref(t, at, extent, what)?, 0..count))
}

/// Bytes `part` of the tile slot at `tile` read to `to`. `turn` counts such reads: they take the
/// channel's ports in turn.
pub(crate) fn read_bytes(tile: DramRange, part: Range<u32>, turn: usize, to: u32) -> Entry {
    move_bytes(words::MoveOp::Read, tile, part, turn, to)
}

/// The bytes at `from` written to bytes `part` of the tile slot at `tile`, `turn` as in [`read_bytes`].
pub(crate) fn write_bytes(from: u32, tile: DramRange, part: Range<u32>, turn: usize) -> Entry {
    move_bytes(words::MoveOp::Write, tile, part, turn, from)
}

/// Bytes `part` of the tile slot at `tile` moved as `op` says, from or to the L1 at `l1`, `turn` as in
/// [`read_bytes`].
fn move_bytes(op: words::MoveOp, tile: DramRange, part: Range<u32>, turn: usize, l1: u32) -> Entry {
    words::Move {
        op,
        channel: u32::from(tile.channel().index()),
        port: (turn % tt_isa::dram::PORTS as usize) as u32,
        offset: tile.offset32() + part.start,
        l1,
        len: part.end - part.start,
    }
    .encode()
}

/// [`read_bytes`] to the same bytes of the L1 slot at `slot`.
pub(crate) fn read_part(tile: DramRange, part: Range<u32>, turn: usize, slot: u32) -> Entry {
    let to = slot + part.start;
    read_bytes(tile, part, turn, to)
}

/// [`write_bytes`] from the same bytes of the L1 slot at `slot`.
pub(crate) fn write_part(slot: u32, tile: DramRange, part: Range<u32>, turn: usize) -> Entry {
    let from = slot + part.start;
    write_bytes(from, tile, part, turn)
}

/// The records and the single entries of a list, each as its own entries, in order.
pub(crate) fn records(entries: &[Entry]) -> impl Iterator<Item = &[Entry]> {
    let mut left = entries;
    std::iter::from_fn(move || {
        let count = record::len(left.first()?[0]);
        let (record, after) = left.split_at(count.min(left.len()));
        left = after;
        Some(record)
    })
}

/// Whether `record`'s first operand is `t`.
pub(crate) fn names(record: &[Entry], t: &TensorRef) -> bool {
    record.get(1..3) == Some(&t.encode())
}

/// Make each list of `jobs` again of what `rewrite` puts out for each of its [`records`].
pub(crate) fn rewrite_lists(
    jobs: &mut [Job],
    mut rewrite: impl FnMut(&[Entry], &mut Vec<Entry>) -> Result<()>,
) -> Result<()> {
    for step in jobs.iter_mut().flatten() {
        if let Step::List { entries, .. } = step {
            let mut list = Vec::with_capacity(entries.len());
            for record in records(entries) {
                rewrite(record, &mut list)?;
            }
            *entries = list;
        }
    }
    Ok(())
}

/// The whole of `tile` read to the slot at `to`. `turn` counts such reads: they take the channel's ports
/// in turn.
pub(crate) fn read_tile(tile: DramRange, to: u32, turn: usize) -> Entry {
    read_bytes(tile, 0..tile.len32(), turn, to)
}

/// A `GATHER` that reads a product's `B` alone: its `A` lies in L1 already.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GatherB {
    /// The slots of `A` and `B`.
    pub(crate) a: u32,
    pub(crate) b: u32,
    /// The product's inner tiles, and `B`'s columns of tiles.
    pub(crate) inner: usize,
    pub(crate) cols: usize,
    /// `B`'s format, and how it is read transposed if it is.
    pub(crate) word: GatherWord,
}

impl GatherB {
    /// The record reading `b`. It names an `A` that is never read, `unread`: a tensor of the format of
    /// `A`'s slot, which the mover checks against it.
    pub(crate) fn record(self, unread: [Entry; 2], b: [Entry; 2]) -> [Entry; 5] {
        self.record_from(0, unread, b)
    }

    /// [`Self::record`] of `B`'s columns of tiles from `first`.
    pub(crate) fn record_from(self, first: usize, unread: [Entry; 2], b: [Entry; 2]) -> [Entry; 5] {
        let head = record::Gather {
            op: record::GatherOp::Gather,
            word: self
                .word
                .with(GatherFlags::A_RESIDENT)
                .with_kt(self.inner as u32),
            a_at: self.a,
            b_at: self.b,
            i0: 0,
            rows: 1,
            j0: first as u32,
            cols: self.cols as u32,
        }
        .encode();
        [head, unread[0], unread[1], b[0], b[1]]
    }
}

/// The word of a gather of a product's operands as `route` takes them: their formats alone.
pub(crate) fn gather_formats(route: SrcRoute) -> GatherWord {
    let l1 = |packed: Option<TileFormat>| packed.map_or(L1Format::Fp32, TileFormat::l1);
    GatherWord::default()
        .with_a_format(l1(route.packed_a()))
        .and_then(|word| word.with_b_format(l1(route.packed_b())))
        .expect("a gather reads a route's formats")
}

/// Set `flags` too in the `GATHER` whose header is `head`.
pub(crate) fn flag_gather(head: &mut Entry, flags: GatherFlags) {
    record::Gather::edit(head, |g| g.word = g.word.with(flags));
}

/// The gather of the `B` of `block` from its columns of tiles from `first`, `A` never named: a
/// [`ResidentBlock`]'s kernel finds it where it lies.
pub(crate) fn gather_of_block(
    block: &ResidentBlock,
    first: usize,
    a: [Entry; 2],
    b: &DramTensor,
) -> [Entry; 5] {
    let gather = GatherB {
        a: 0,
        b: block.b_at,
        inner: block.kt,
        cols: block.cols,
        word: gather_formats(block.route),
    };
    let mut b = b.tensor_ref().encode();
    if block.b_by_column {
        record::RefMarks::L1_BY_COLUMN.add_to(&mut b[0]);
    }
    gather.record_from(first, a, b)
}

/// The reference of a tile row of `cols` columns where `like` lies, for an `A` that a gather names and
/// never reads ([`GatherB::record`]).
pub(crate) fn unread_row(like: &DramTensor, cols: usize) -> [Entry; 2] {
    let mut reference = like.placement.tensor_ref(cols.div_ceil(32));
    reference.first = 0;
    reference.encode()
}

/// Bytes of one row of one face: what a tile's row is read and written in, two of them a tile.
const FACE_ROW: u32 = 64;

/// Where the half `half` (16 columns) of row `row` of a tile lies, from the slot's base.
pub(crate) fn face_row(row: usize, half: usize) -> u32 {
    SLOT_DATA + ((2 * (row / 16) + half) * 1024) as u32 + (row % 16) as u32 * FACE_ROW
}

/// Half `half` of row `row` (0..32) of the tile at `tile` read to `to`, `turn` as in [`read_bytes`].
pub(crate) fn read_face_row(
    tile: DramRange,
    [row, half]: [usize; 2],
    turn: usize,
    to: u32,
) -> Entry {
    let at = face_row(row, half);
    read_bytes(tile, at..at + FACE_ROW, turn, to)
}

/// The 64 bytes at `from` written to half `half` of row `row` of the tile at `tile`.
pub(crate) fn write_face_row(from: u32, tile: DramRange, [row, half]: [usize; 2]) -> Entry {
    let at = face_row(row, half);
    write_bytes(from, tile, at..at + FACE_ROW, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(what: &'static str) -> Job {
        vec![Step::List {
            what,
            entries: Vec::new(),
        }]
    }

    fn names(jobs: &[Job]) -> Vec<&'static str> {
        let name = |job: &Job| match job.first() {
            Some(Step::List { what, .. }) => what,
            _ => "",
        };
        jobs.iter().map(name).collect()
    }

    /// Five chains on two units: chain `n`'s jobs in order on unit `n % 2`, the shorter unit's round
    /// filled with an empty job.
    #[test]
    fn a_chain_stays_on_its_unit() {
        let lists = vec![
            vec![named("a0"), named("a1")],
            vec![named("b0")],
            vec![named("c0")],
        ];
        assert_eq!(
            names(&in_rounds(lists, 2)),
            ["a0", "b0", "a1", "", "c0", ""]
        );
        assert!(in_rounds::<Job>(Vec::new(), 4).is_empty());
    }

    #[test]
    fn a_face_row_is_where_the_tile_has_it() {
        for row in [0, 15, 16, 31] {
            for half in [0, 1] {
                let datum = tt_isa::dm::face_index(row, 16 * half) as u32;
                assert_eq!(face_row(row, half), SLOT_DATA + 4 * datum);
            }
        }
    }
}
