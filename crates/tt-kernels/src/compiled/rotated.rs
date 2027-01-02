//! A large dense product as a compiled program in which every unit multiplies, `A` is multicast along the
//! grid's rows and `B` goes round its columns.
//!
//! The grid's row `i` holds a strip of `A`'s rows and its column `j` one of `B`'s columns; the unit there keeps
//! the sums of its block of the product in L1 while `K` passes by in chunks, the packer adding each chunk's
//! ([`accumulating_kernel`]). The chunks are in groups of one a grid row. In step `l` of a group, row `i` works
//! on the group's chunk `i - l`, round the group, so:
//!
//! - **`B`**: each unit reads its own chunk of a group from GDDR, ahead, a slice a step; every later one it copies out
//!   of the L1 of the unit in the row above, which has just worked on it. That is one hop the way NoC #0
//!   goes, and no two units share a link.
//! - **`A`**: all of a row work on one chunk, so its strip is multicast, by one fixed sender a rectangle, the unit at
//!   its last corner. NoC #1 comes into the rectangle there: no sender's tree meets another's
//!   (`docs/learnings/silicon-operating-notes.md`, "A multicast that never ends"). The row's other units
//!   read the strip, an equal piece each, and write it into the senders' L1. A sender's writes are its multicasts alone.
//!
//! Every operand tile is read once. A transposed `B` is read as it lies, its tile `(j, k)` to where tile `(k, j)`
//! belongs, and the unpacker turns each: nothing between units knows of it.
//!
//! No step waits for what the one before it sets off: a strip lands in one of [`LANDINGS`] places while two are
//! under the kernels, and its pieces reach the senders a step before that. A command list holds some fifteen
//! batches, and one list ends before the next begins, so no send may be the last of its list: each list opens with a batch
//! that computes nothing and sends for the first of its steps.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use tt_isa::dataflow::Action;
use tt_isa::dm::record::{GatherFlags, GatherWord};
use tt_isa::dm::{record, LIST_MAX, MCAST_LEN_MAX, TILE_SLOT};
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};
use tt_isa::sync::Semaphore;

use super::CompiledProgram;
use crate::between_units::{copy_from, copy_to, At, CreditSlot, Rect};
use crate::code::Programs;
use crate::job::{gather_formats, push_chunk, read_tile, Entry, ListNames};
use crate::l1::{Buf, Placed, Requirements};
use crate::matmul::{
    accumulating_kernel, subblock_init, Accumulated, Arithmetic, Fidelity, MatmulSemaphores, Out,
    ReloadSemaphores, Slots, SrcRoute,
};
use crate::memo::KeptPrograms;
use crate::runtime::SemaphoreInit;
use crate::tensor::{DramAlloc, DramTensor, Job, Layout, Operand, Pad, TensorError};
use crate::tile_op::dst::DstPlan;
use crate::tile_op::matmul::result_elem;
use crate::tile_op::multicast::transfer;

/// How many strips of `A` have landed in a unit's L1.
const READY: CreditSlot = CreditSlot::new(0);
/// How often a landing is free in the rectangle and under the row's other senders, a word a landing at a
/// sender: one count would let a fast unit's next landing stand for a slow one's.
const FREED: [CreditSlot; LANDINGS] = [CreditSlot::new(1), CreditSlot::new(2), CreditSlot::new(3)];
/// Pieces of strips that have landed at a sender, a word for the even steps' and one for the odd: a reader may be a
/// step ahead of another, and its next piece must not stand for the other's.
const PIECES: [CreditSlot; 2] = [CreditSlot::new(4), CreditSlot::new(5)];
/// How many chunks of `B` the unit above has for this one to copy, and how many of this one's the unit below has copied.
const HELD: CreditSlot = CreditSlot::new(6);
const COPIED: CreditSlot = CreditSlot::new(7);

/// Places a strip lands in at a unit that is no sender: two under the kernels, and one that comes ahead of them.
const LANDINGS: usize = 3;
/// Strips a sender holds. Its row's pieces of step `s`'s strip come once the readers have seen step `s - 1`'s, which the
/// senders sent when their kernels of step `s - 4` were done.
const SENDER_STRIPS: usize = 4;
/// Pieces of strips that a reader holds: a list's first batch takes two, and the next may begin before they are sent.
const PIECES_HELD: usize = 3;
/// Chunks of `B` from the unit above that a unit holds: two under the kernels, and one that comes ahead of them.
const PASSED_CHUNKS: usize = 3;

/// A timing probe: what of a rotated product's traffic is left out, credits and all else as ever. The products are
/// **wrong**; only their time means anything.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Without {
    /// The reads of `A`'s pieces from GDDR, and of each unit's own chunks of `B`.
    pub a_reads: bool,
    pub b_reads: bool,
    /// The bytes of the pieces sent to the row's senders, of the multicasts, and of the chunks passed on.
    pub pieces: bool,
    pub multicasts: bool,
    pub passes: bool,
    /// The product's writes.
    pub result: bool,
    /// Command lists past the fewest that hold the steps.
    pub more_lists: usize,
    /// A step's kernel starting before the one before it is done.
    pub overlap: bool,
    /// How many times more a step's program runs its kernel: what a kernel costs, apart from its program.
    pub repeats: u32,
    /// The turn of each tile of a transposed `B`: a gate's negative control.
    pub turn: bool,
}

static WITHOUT: crate::probe::Probe<Without> = crate::probe::Probe::unset();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_without(what: Without) {
    WITHOUT.set(what);
}

fn without() -> Without {
    WITHOUT.get().unwrap_or_default()
}

/// `a @ op(b)` with its operands passed round the grid, to be compiled ([`Session::compile_rotated`]).
///
/// [`Session::compile_rotated`]: crate::session::Session::compile_rotated
#[derive(Clone, Copy)]
pub struct Rotated<'a> {
    pub a: &'a DramTensor,
    pub b: Operand<'a>,
    pub fidelity: Fidelity,
    /// What the product is packed as. Its sums are FP32 until the last chunk.
    pub out: Out,
    /// How many groups of one chunk a grid row `K` is cut in; the fewest that L1 has room for if not given.
    pub groups: Option<usize>,
}

fn refused<T>(why: impl std::fmt::Display) -> Result<T, TensorError> {
    Err(TensorError::Shape(format!("a rotated product: {why}")))
}

/// Part `i` of `n` things dealt evenly in `parts`.
fn part(n: usize, parts: usize, i: usize) -> Range<usize> {
    i * n / parts..(i + 1) * n / parts
}

/// Where a unit's operands and sums lie, the same on every unit.
#[derive(Clone, Copy)]
struct Addresses {
    /// The places that strips of `A` land in, and the one more of a sender.
    strips: [u32; SENDER_STRIPS],
    /// The pieces that the other units read, in turns, in the same L1 as a sender's last strip.
    pieces: [u32; PIECES_HELD],
    /// The slots that it copies `B`'s chunks to, and the chunk of its own.
    passed: [u32; PASSED_CHUNKS],
    own: u32,
    sums: u32,
}

/// A product's cut, its L1 and what the lists are made from.
struct Lists<'a> {
    product: Rotated<'a>,
    c: &'a DramTensor,
    /// The product's `[m, k, n]` in tiles.
    grid: [usize; 3],
    /// Chunks, one a grid row in each group.
    chunks: usize,
    /// How many command lists the steps are dealt to.
    lists: usize,
    slots: Slots,
    formats: GatherWord,
    /// Where tile `(k, j)` of a unit's chunk of `op(B)` lies in its slots: behind `(k - 1, j)`, or behind `(k, j - 1)`.
    by_column: bool,
    at: Addresses,
    /// The grid's rows of units, top first, and each row's rectangles.
    rows: Vec<Vec<At>>,
    rects: Vec<Vec<Rect>>,
}

/// The fewest rows, and the least work in pairs of tiles, for which a product was seen to be quicker passed round the
/// grid than in blocks: twice as fast at 16 x 64 x 64 tiles, 32 x 32 x 64 and 32 x 64 x 32, and nothing smaller was
/// timed (`1798909993`, `1798910054`).
const PAYS: (usize, usize) = (512, 16 * 64 * 64);

impl Rotated<'_> {
    /// Whether it is large enough to be quicker than the session's blocks.
    pub(crate) fn pays(&self) -> bool {
        let ([mt, kt], nt) = (self.a.grid(), self.b.dims()[1].div_ceil(32));
        self.a.rows >= PAYS.0 && mt * kt * nt >= PAYS.1
    }

    pub(crate) fn compile(
        &self,
        alloc: &mut DramAlloc,
        units: &[At],
    ) -> Result<CompiledProgram, TensorError> {
        let [inner, cols] = self.b.dims();
        let ([mt, kt], nt) = (self.a.grid(), cols.div_ceil(32));
        if self.a.cols != inner {
            return refused("its operands do not match");
        }
        let Some(route) = SrcRoute::edges(self.a.format(), self.b.tensor.format()) else {
            return refused("no route for its formats");
        };
        let rows = rows_of(units)?;
        let (high, wide) = (rows.len(), rows[0].len());
        if high < 3 {
            // A unit's own chunk of the next group is read while two others' are under its kernels.
            return refused("fewer than three rows of units");
        }
        if mt < high || nt < wide || kt < high {
            return refused(format!("[{mt}, {kt}, {nt}] tiles on {high} x {wide} units"));
        }
        let (across, most) = (
            nt.div_ceil(wide),
            crate::datapath::pack_run_tiles(SLOT_BYTES),
        );
        if across > most {
            return refused(format!(
                "blocks {across} tiles across, where the packer walks {most}"
            ));
        }
        let rects: Vec<Vec<Rect>> = rows
            .iter()
            .map(|row| crate::residency::rectangles(row))
            .collect();
        if rects.iter().flatten().any(|(a, b)| a == b) {
            return refused("a unit with no neighbour in its row");
        }
        let slots = route.slots();
        let piece = |kq: usize| {
            let readers = rows[0].len() - rects[0].len();
            (mt.div_ceil(high) * kq).div_ceil(readers)
        };
        let places = |groups: usize| {
            let kq = kt.div_ceil(high * groups);
            let tiles = [mt.div_ceil(high), kq, nt.div_ceil(wide)];
            place(tiles, piece(kq), slots)
        };
        let most = self.groups.unwrap_or(kt / high);
        let least = self.groups.unwrap_or(1);
        // What the cuts tried would take is not the op's to note: the one taken is laid out again.
        let fits = |&groups: &usize| places(groups).is_ok();
        let Some(groups) = crate::l1::unnoted(|| (least..=most).find(fits)) else {
            return refused(format!("[{mt}, {kt}, {nt}] tiles do not fit its units' L1"));
        };
        let placed = places(groups)?;
        let c = DramTensor::alloc_elem(alloc, self.a.rows, cols, result_elem(self.out))?;
        let mut lists = Lists {
            product: *self,
            c: &c,
            grid: [mt, kt, nt],
            chunks: groups * high,
            lists: 1,
            slots,
            formats: gather_formats(route),
            by_column: !self.b.transposed && self.b.tensor.placement.layout() == Layout::ByColumn,
            at: placed.at,
            rows,
            rects,
        };
        let sems = (placed.pack, placed.reload, placed.done);
        let kernels = Kernels {
            how: Arithmetic::from((route, self.fidelity)),
            sems,
            init: subblock_init(&placed.l1.semaphore_init(), sems.0, DstPlan::HALF),
        };
        let fits = |lists: &Lists<'_>| {
            let unit = |&tile: &At| lists.unit(tile).fits();
            units.iter().all(unit)
        };
        while !fits(&lists) {
            lists.lists += 1;
            if lists.lists > lists.chunks {
                return refused("a step's moves do not fit one list");
            }
        }
        lists.lists += without().more_lists;
        let job = |&tile: &At| lists.unit(tile).job(&kernels);
        let jobs = units.iter().map(job).collect::<Result<Vec<Job>, _>>()?;
        let desc = crate::graph::OpDesc::new("rotated matmul", [self.a, self.b.tensor], [&c]);
        let flops = 2 * self.a.rows as u64 * self.a.cols as u64 * cols as u64;
        Ok(CompiledProgram {
            tiles: units.to_vec(),
            work: crate::tensor::Work { out: c, jobs, desc },
            l1: placed.l1,
            pad: Pad::Zero,
            flops,
            fidelity: self.fidelity,
        })
    }
}

/// The units in rows, if they are a whole grid of at least two by two.
fn rows_of(units: &[At]) -> Result<Vec<Vec<At>>, TensorError> {
    let mut rows = std::collections::BTreeMap::<u8, Vec<At>>::new();
    for &at in units {
        rows.entry(at.1).or_default().push(at);
    }
    let mut rows: Vec<Vec<At>> = rows.into_values().collect();
    rows.iter_mut().for_each(|row| row.sort_unstable());
    let columns = |row: &[At]| row.iter().map(|at| at.0).collect::<Vec<u8>>();
    let whole = rows.len() > 1 && rows[0].len() > 1;
    if !whole || rows.iter().any(|row| columns(row) != columns(&rows[0])) {
        return refused("its units are not a whole grid");
    }
    Ok(rows)
}

const DONE: &str = "rotated done";

struct Place {
    l1: Placed,
    at: Addresses,
    pack: MatmulSemaphores,
    reload: ReloadSemaphores,
    /// What lets a step's kernel start while the one before still runs ([`Programs::overlapped`]).
    done: Semaphore,
}

/// The L1 of blocks of `[rows, K, columns]` tiles, whose strips are read in pieces of `piece` tiles.
fn place([mb, kq, nb]: [usize; 3], piece: usize, slots: Slots) -> Result<Place, TensorError> {
    let mut req = Requirements::new(1);
    let (strip, piece) = (
        (mb * kq) as u64 * u64::from(slots.a),
        piece as u64 * u64::from(slots.a),
    );
    let chunk = (kq * nb) as u64 * u64::from(slots.b);
    let mut buf = |name, bytes| -> Buf { req.scratch(name, bytes, 64, 0..1) };
    let strips = [
        buf("rotated A, landing 0", strip),
        buf("rotated A, landing 1", strip),
        buf("rotated A, landing 2", strip),
        buf("rotated A, pieces", strip.max(PIECES_HELD as u64 * piece)),
    ];
    let passed = [
        buf("rotated B, slot 0", chunk),
        buf("rotated B, slot 1", chunk),
        buf("rotated B, slot 2", chunk),
    ];
    let own = buf("rotated B, its own", chunk);
    let sums = buf("rotated sums", (mb * nb) as u64 * TILE_SLOT);
    MatmulSemaphores::declare(&mut req, 0..1);
    ReloadSemaphores::declare(&mut req);
    req.semaphore(DONE, 0, 0..1);
    let plan = req
        .plan(crate::l1::arena())
        .or_else(|e| refused(format!("[{mb}, {kq}, {nb}] tiles a unit: {e}")))?;
    let strips = strips.map(|b| plan.addr(b));
    let at = Addresses {
        strips,
        pieces: [0, 1, 2].map(|n| strips[3] + n * piece as u32),
        passed: passed.map(|b| plan.addr(b)),
        own: plan.addr(own),
        sums: plan.addr(sums),
    };
    let l1 = Placed::new(Arc::new(req), plan, 0);
    let (pack, reload) = (MatmulSemaphores::placed(&l1), ReloadSemaphores::placed(&l1));
    let done = l1.semaphore(DONE);
    Ok(Place {
        l1,
        at,
        pack,
        reload,
        done,
    })
}

struct Kernels {
    how: Arithmetic,
    sems: (MatmulSemaphores, ReloadSemaphores, Semaphore),
    init: Vec<SemaphoreInit>,
}

impl Kernels {
    /// The programs of `chunk`, or of a batch that computes nothing.
    fn programs(&self, chunk: Option<Accumulated>) -> Result<Programs, TensorError> {
        type Key = (
            Option<Accumulated>,
            Arithmetic,
            (MatmulSemaphores, ReloadSemaphores, Semaphore),
            bool,
            u32,
        );
        static KEPT: KeptPrograms<Key, Option<Programs>> =
            KeptPrograms::new("rotated matmul programs");
        let Without {
            overlap: apart,
            repeats,
            ..
        } = without();
        let made = KEPT.get_or_build(
            (chunk, self.how, self.sems, apart, repeats),
            (),
            |keep, key, ()| {
                let (chunk, how, (pack, reload, done), apart, repeats) = key;
                match chunk {
                    Some(chunk) => {
                        let made = accumulating_kernel(chunk, *how, (*pack, *reload));
                        // A result's kernel reads the sums that the one before it packs.
                        let made = made.map(|(roles, family)| (repeated(roles, *repeats), family));
                        made.map(|(roles, family)| match *apart || chunk.result.is_some() {
                            true => keep.programs(roles),
                            false => keep.programs(roles).overlapped(keep, *done, family),
                        })
                    }
                    None => Some(keep.programs(Default::default())),
                }
            },
        );
        made.ok_or_else(|| {
            TensorError::Shape(format!(
                "a rotated product: no kernel for {chunk:?} in {:?}",
                self.how
            ))
        })
    }
}

/// `roles` run `1 + more` times, each behind a word that no loop holds.
fn repeated((ins, loops): crate::code::LoopedRoles, more: u32) -> crate::code::LoopedRoles {
    use crate::code::Loop;
    if more == 0 {
        return (ins, loops);
    }
    let count = more + 1;
    let loops = [0, 1, 2].map(|t| {
        let all = Loop {
            start: 1,
            len: ins[t].len() as u32,
            count,
        };
        let inner = loops[t].iter().map(|l| Loop {
            start: l.start + 1,
            ..*l
        });
        std::iter::once(all).chain(inner).collect()
    });
    let ins = ins.map(|ins| std::iter::once(tt_isa::sfpu::nop()).chain(ins).collect());
    (ins, loops)
}

impl Lists<'_> {
    fn unit(&self, me: At) -> Unit<'_> {
        let of = |rows: &[Vec<At>]| {
            rows.iter()
                .enumerate()
                .find_map(|(i, row)| Some((i, row.iter().position(|&at| at == me)?)))
        };
        let (i, j) = of(&self.rows).expect("a unit of the grid");
        let holds = |(a, b): &Rect| (a.0..=b.0).contains(&me.0);
        let rect = *self.rects[i]
            .iter()
            .find(|r| holds(r))
            .expect("its rectangle");
        let senders: Vec<At> = self.rects[i].iter().map(|r| r.1).collect();
        let readers: Vec<At> = self.rows[i]
            .iter()
            .filter(|at| !senders.contains(at))
            .copied()
            .collect();
        let high = self.rows.len();
        Unit {
            of: self,
            me,
            i,
            j,
            rect,
            above: self.rows[(i + high - 1) % high][j],
            below: self.rows[(i + 1) % high][j],
            piece: readers.iter().position(|&at| at == me),
            readers: readers.len(),
            senders,
        }
    }

    /// The `K` tiles of chunk `q`.
    fn inner(&self, q: usize) -> Range<usize> {
        part(self.grid[1], self.chunks, q)
    }
}

/// What a unit does at a time: a step's kernel, or what opens a list.
#[derive(Clone, Copy)]
struct Batch {
    step: Option<usize>,
    /// The step that the list begins with, or the one after this, and the one behind the list's last.
    next: usize,
    end: usize,
}

impl Batch {
    /// The step whose strip is multicast in this batch.
    fn multicast(self) -> Option<usize> {
        Some(self.next).filter(|&s| s < self.end)
    }

    /// The steps whose strips' pieces are read and handed in.
    fn pieces(self) -> Range<usize> {
        let first = self.next + usize::from(self.step.is_some());
        first.min(self.end)..(self.next + 2).min(self.end)
    }
}

/// The unit in row `i` and column `j` of the grid.
struct Unit<'l> {
    of: &'l Lists<'l>,
    me: At,
    i: usize,
    j: usize,
    /// The units of its row that its strips are multicast to with it.
    rect: Rect,
    above: At,
    below: At,
    /// Which piece of its row's strips it reads, if it is no sender.
    piece: Option<usize>,
    /// The pieces a strip is read in.
    readers: usize,
    /// The units of its row that multicast, one a rectangle.
    senders: Vec<At>,
}

impl Unit<'_> {
    /// Chunks a group has: one a grid row.
    fn group(&self) -> usize {
        self.of.rows.len()
    }

    /// The chunk of `K` that its row works on in step `t`.
    fn chunk(&self, t: usize) -> usize {
        let high = self.group();
        t / high * high + (self.i + high - t % high) % high
    }

    fn strip(&self) -> Range<usize> {
        part(self.of.grid[0], self.group(), self.i)
    }

    fn columns(&self) -> Range<usize> {
        part(self.of.grid[2], self.of.rows[0].len(), self.j)
    }

    fn sends(&self) -> bool {
        self.piece.is_none()
    }

    /// Where step `t`'s strip lies here: a sender keeps it where it came in.
    fn strip_at(&self, t: usize) -> u32 {
        let turn = if self.sends() {
            SENDER_STRIPS
        } else {
            LANDINGS
        };
        self.of.at.strips[t % turn]
    }

    /// Whether step `t`'s chunk of `B` is the unit's own, not one passed on to it.
    fn starts_group(&self, t: usize) -> bool {
        t % self.group() == 0
    }

    fn passed_at(&self, t: usize) -> u32 {
        match self.starts_group(t) {
            true => self.of.at.own,
            false => self.of.at.passed[t % PASSED_CHUNKS],
        }
    }

    /// The batches of each command list.
    fn batches(&self) -> impl Iterator<Item = Vec<Batch>> + '_ {
        let chunks = self.of.chunks;
        (0..self.of.lists).map(move |n| {
            let steps = part(chunks, self.of.lists, n);
            let end = steps.end;
            let first = Batch {
                step: None,
                next: steps.start,
                end,
            };
            let next = move |t| Batch {
                step: Some(t),
                next: t + 1,
                end,
            };
            std::iter::once(first).chain(steps.map(next)).collect()
        })
    }

    /// Whether each of its command lists holds its batches.
    fn fits(&self) -> bool {
        use crate::session::{GROUP_MAX, LINKED_CHUNK, LINKED_LIST};
        self.batches().all(|batches| {
            let entries =
                |&batch: &Batch| self.reads(batch).len() + self.writes(batch).len() + LINKED_CHUNK;
            let all: usize = batches.iter().map(entries).sum();
            batches.len() <= GROUP_MAX && all + LINKED_LIST <= LIST_MAX as usize
        })
    }

    fn job(&self, kernels: &Kernels) -> Result<Job, TensorError> {
        let mut job = Job::new();
        // Another op's kernel may have run before a list's first step.
        let in_lists = self.batches().flat_map(|list| list.into_iter().enumerate());
        for (place, batch) in in_lists {
            let setup = place == 1;
            let names = ListNames {
                // The session cuts a job's lists before a batch of another name.
                reads: match batch.step {
                    Some(_) => crate::matmul::weight_stream::HELD,
                    None => "rotated reads",
                },
                writes: "rotated writes",
            };
            let programs = kernels.programs(batch.step.map(|t| self.code(t, setup)))?;
            let (read, write) = (self.reads(batch), self.writes(batch));
            push_chunk(&mut job, names, read, (programs, &kernels.init), write);
        }
        Ok(job)
    }

    fn code(&self, t: usize, setup: bool) -> Accumulated {
        Accumulated {
            tiles: [
                self.strip().len(),
                self.of.inner(self.chunk(t)).len(),
                self.columns().len(),
            ],
            a_at: self.strip_at(t),
            b_at: self.passed_at(t),
            sums_at: self.of.at.sums,
            slots: self.of.slots,
            b_by_column: self.of.by_column,
            b_transposed: self.of.product.b.transposed && !without().turn,
            first: t == 0,
            setup,
            result: Some(self.of.product.out)
                .filter(|&out| out != Out::Fp32 && t + 1 == self.of.chunks),
        }
    }

    /// B's list. Its reserves mean that the kernel two batches back is done, and that NC has sent what it did
    /// in that batch: the slots of the step two before this one are free.
    fn reads(&self, batch: Batch) -> Vec<Entry> {
        let mut list = vec![transfer(Action::Reserve)];
        if let Some(s) = batch.multicast() {
            // With its slot free, the kernel that took step `s - 3`'s strip has read it.
            let freed = FREED[s % LANDINGS];
            let own = if self.sends() { self.me } else { self.rect.1 };
            list.push(freed.add(own, 1));
            if self.sends() {
                let others = self.senders.iter().filter(|&&at| at != self.me);
                list.extend(others.map(|&at| freed.add(at, 1)));
            }
        }
        list.extend(batch.pieces().flat_map(|s| self.piece_reads(s)));
        // NC sends while the rest still comes in.
        list.push(transfer(Action::Push));
        let chunks = self.of.chunks;
        // The chunk of `B` for step `next`; a list's first batch finds it there, but for the product's first.
        let next = batch.next;
        if batch.step.is_some() && next < chunks {
            // What lay there has been read by its kernel, and by the unit below.
            list.push(COPIED.wait(self.copied(next - 1)));
            if !self.starts_group(next) {
                list.push(HELD.wait(self.copied(next + 1)));
                list.extend(self.copy(next));
            }
        }
        if batch.step.is_some() || next == 0 {
            list.extend(self.own_reads(batch.step));
            if next + 1 < chunks && !self.starts_group(next + 1) {
                list.push(HELD.add(self.below, 1));
            }
            if next > 0 && next < chunks && !self.starts_group(next) {
                list.push(COPIED.add(self.above, 1));
            }
        }
        if let Some(t) = batch.step {
            list.push(READY.wait(t as u32 + 1));
        }
        list
    }

    /// Step `t`'s chunk of `B`, out of the L1 of the unit above.
    fn copy(&self, t: usize) -> Vec<Entry> {
        let tiles = self.of.inner(self.chunk(t)).len() * self.columns().len();
        let bytes = match without().passes {
            true => 64,
            false => tiles as u32 * self.of.slots.b,
        };
        let to = self.of.at.passed[t % PASSED_CHUNKS];
        copy_from(self.above, self.passed_at(t - 1), to, bytes).collect()
    }

    /// The steps before `t` whose chunk of `B` came from the unit above.
    fn copied(&self, t: usize) -> u32 {
        (t - t.div_ceil(self.group())) as u32
    }

    /// The tiles of step `t`'s strip, row-major, that this unit reads.
    fn piece_of(&self, t: usize) -> Range<usize> {
        let tiles = self.strip().len() * self.of.inner(self.chunk(t)).len();
        self.piece
            .map_or(0..0, |piece| part(tiles, self.readers, piece))
    }

    /// Its piece of step `s`'s strip.
    fn piece_reads(&self, s: usize) -> Vec<Entry> {
        if without().a_reads {
            return Vec::new();
        }
        let (inner, rows) = (self.of.inner(self.chunk(s)), self.strip());
        let a = self.of.product.a;
        let tiles = self.piece_of(s);
        let first = tiles.start;
        let read = |tile: usize| {
            let (i, k) = (
                rows.start + tile / inner.len(),
                inner.start + tile % inner.len(),
            );
            let to = self.of.at.pieces[s % PIECES_HELD] + (tile - first) as u32 * self.of.slots.a;
            read_tile(
                a.placement.slot(i * self.of.grid[1] + k),
                to,
                tile + self.me.1 as usize,
            )
        };
        tiles.map(read).collect()
    }

    /// The slice, in step `t`'s batch, of the chunk of `B` that the unit reads itself: the first group's all
    /// at once, before any step, a later one's over the steps since the last one's was read, all but the last of them,
    /// `high (g - 1) + 2 .. high g`.
    fn own_reads(&self, t: Option<usize>) -> Vec<Entry> {
        if without().b_reads {
            return Vec::new();
        }
        let high = self.group();
        let (group, slice, slices) = match t {
            None => (0, 0, 1),
            Some(t) => {
                let Some(slice) = (t % high).checked_sub(2) else {
                    return Vec::new();
                };
                (t / high + 1, slice, high - 2)
            }
        };
        if group * high >= self.of.chunks {
            return Vec::new();
        }
        let (inner, columns) = (self.of.inner(self.chunk(group * high)), self.columns());
        let Operand {
            tensor: b,
            transposed,
        } = self.of.product.b;
        let (nt, at) = (self.of.grid[2], self.of.at.own);
        let (slot, count) = (self.of.slots.b, inner.len());
        if transposed || self.of.by_column {
            // In L1 a line of tiles behind another, `op(B)`'s rows or, as `by_column` says, its columns: each a tile column
            // of `B` as it is stored, one run in GDDR where `B` is laid so.
            let (lines, long) = match transposed {
                true => (count, columns.len()),
                false => (columns.len(), count),
            };
            let stored = |line: usize, n: usize| match transposed {
                true => (columns.start + n) * self.of.grid[1] + inner.start + line,
                false => (inner.start + n) * nt + columns.start + line,
            };
            let most = match b.placement.layout() {
                Layout::ByColumn => (tt_isa::noc::niu::MAX_REQUEST_BYTES / slot) as usize,
                Layout::Interleaved => 1,
            };
            let runs: Vec<(usize, usize)> = (0..lines)
                .flat_map(|line| (0..long).step_by(most).map(move |n| (line, n)))
                .collect();
            return runs[part(runs.len(), slices, slice)]
                .iter()
                .map(|&(line, n)| {
                    let from = b.placement.slot(stored(line, n));
                    tt_isa::dm::words::Move {
                        op: tt_isa::dm::words::MoveOp::Read,
                        channel: u32::from(from.channel().index()),
                        port: ((line + n / most + self.i) % 2) as u32,
                        offset: from.offset32(),
                        l1: at + (line * long + n) as u32 * slot,
                        len: most.min(long - n) as u32 * slot,
                    }
                    .encode()
                })
                .collect();
        }
        let some = part(count, slices, slice);
        if some.is_empty() {
            return Vec::new();
        }
        let (a, mut from) = (self.of.product.a.tensor_ref().encode(), b.tensor_ref());
        from.first += ((inner.start + some.start) * nt) as u32;
        let from = from.encode();
        let word = self.of.formats.with(GatherFlags::A_RESIDENT);
        let head = record::Gather {
            op: record::GatherOp::Gather,
            word: word.with_kt(some.len() as u32),
            a_at: self.of.at.strips[0],
            b_at: at + (some.start * columns.len()) as u32 * slot,
            i0: self.strip().start as u32,
            rows: 1,
            j0: columns.start as u32,
            cols: columns.len() as u32,
        };
        vec![head.encode(), a[0], a[1], from[0], from[1]]
    }

    /// NC's list: what it sends for the next step, ahead of any result; after the last step, the product.
    fn writes(&self, batch: Batch) -> Vec<Entry> {
        let mut list = vec![transfer(Action::Wait)];
        if self.sends() {
            list.extend(
                batch
                    .multicast()
                    .into_iter()
                    .flat_map(|s| self.multicast(s)),
            );
        } else {
            for s in batch.pieces() {
                // The senders' places for it are free.
                list.push(READY.wait(s as u32));
                list.extend(self.hand_in(s));
            }
        }
        list.push(transfer(Action::Pop));
        if batch.step.is_some_and(|t| t + 1 == self.of.chunks) {
            list.extend(self.result());
            list.extend(self.clear());
        }
        list
    }

    /// Its piece of step `t`'s strip, to each of the row's senders.
    fn hand_in(&self, t: usize) -> Vec<Entry> {
        let (tiles, slot) = (self.piece_of(t), self.of.slots.a);
        let to = self.of.at.strips[t % SENDER_STRIPS] + tiles.start as u32 * slot;
        let from = self.of.at.pieces[t % PIECES_HELD];
        let mut list = Vec::new();
        for &sender in &self.senders {
            let bytes = match without().pieces {
                true => 64,
                false => tiles.len() as u32 * slot,
            };
            list.extend(copy_to(sender, from, to, bytes));
            list.push(PIECES[t % 2].add(sender, 1));
        }
        list
    }

    /// Step `t`'s strip to its rectangle, once it is whole here and the place it goes to is free everywhere.
    fn multicast(&self, t: usize) -> Vec<Entry> {
        let tiles = self.strip().len() * self.of.inner(self.chunk(t)).len();
        let bytes = match without().multicasts {
            true => 64,
            false => tiles as u32 * self.of.slots.a,
        };
        debug_assert!(bytes <= MCAST_LEN_MAX);
        vec![
            PIECES[t % 2].wait(((t / 2 + 1) * self.readers) as u32),
            FREED[t % LANDINGS].wait(((t / LANDINGS + 1) * self.frees()) as u32),
            READY.tell_after(
                self.rect,
                self.strip_at(t),
                self.of.at.strips[t % LANDINGS],
                bytes,
            ),
        ]
    }

    /// Who frees a landing at this sender: its rectangle's units, itself too, and the row's other senders.
    fn frees(&self) -> usize {
        usize::from(self.rect.1 .0 - self.rect.0 .0) + self.senders.len()
    }

    fn result(&self) -> Vec<Entry> {
        let (rows, columns) = (self.strip(), self.columns());
        let head = record::Scatter {
            out_at: self.of.at.sums + SLOT_DATA,
            stride: SLOT_BYTES,
            i0: rows.start as u32,
            rows: rows.len() as u32,
            j0: columns.start as u32,
            cols: columns.len() as u32,
        };
        if without().result {
            return Vec::new();
        }
        let mut list = vec![head.encode()];
        list.extend(self.of.c.tensor_ref().encode());
        list
    }

    /// The credit words it counted in back to zero.
    fn clear(&self) -> Vec<Entry> {
        let chunks = self.of.chunks;
        let copied = self.copied(chunks);
        let mut counts = HashMap::from([(READY.index(), (READY, chunks as u32))]);
        let mut count = |word: CreditSlot, n: u32| {
            counts.insert(word.index(), (word, n));
        };
        count(HELD, copied);
        count(COPIED, copied);
        if self.sends() {
            count(PIECES[0], (chunks.div_ceil(2) * self.readers) as u32);
            count(PIECES[1], (chunks / 2 * self.readers) as u32);
            for (n, word) in FREED.into_iter().enumerate() {
                let strips = (n..chunks).step_by(LANDINGS).count();
                count(word, (strips * self.frees()) as u32);
            }
        }
        let mut counts: Vec<(CreditSlot, u32)> = counts.into_values().collect();
        counts.sort_unstable_by_key(|(word, _)| word.index());
        let counted = counts.into_iter().filter(|c| c.1 > 0);
        counted.map(|(word, n)| word.take(self.me, n)).collect()
    }
}
