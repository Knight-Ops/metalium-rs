//! A streamed product's jobs: its units' seats, their L1, and the reads, multicasts and hand-offs of
//! each chunk.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use super::roles::{chunk_programs, ChunkCode, Sems, Start};
use super::{even, Feed, Probe, Shape, BUILT, HELD, MISROUTE, PARTS, PROBE, ROWS, WIDTH};
use crate::between_units::{copy_to, At, CreditSlot, Rect};
use crate::code::Programs;
use crate::job::{gather_formats, push_chunk, slot, Entry, ListNames, IDLE};
use crate::l1::{Buf, Placed, Plan, Requirements, Sem};
use crate::matmul::items::out_tile;
use crate::matmul::{
    pair_order, Fidelity, MatmulSemaphores, Out, PairOrder, ReloadSemaphores, Slots, SrcRoute,
};
use crate::runtime::SemaphoreInit;
use crate::tensor::{
    self, DramAlloc, DramTensor, Elem, Job, ResultAs, Step, TensorError, TransferBatch, Work,
};
use crate::tile_op::matmul::result_elem;
use crate::tile_op::multicast::transfer;
use tt_isa::dataflow::Action;
use tt_isa::dm::record::{GatherFlags, GatherWord, TensorRef};
use tt_isa::dm::{record, words, MCAST_LEN_MAX, TILE_SLOT};
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};

/// The credit words of a partial handed on: how many the second part's unit has been sent, and how
/// many it has taken.
pub(super) const SENT: CreditSlot = CreditSlot::new(0);
const TAKEN: CreditSlot = CreditSlot::new(1);
/// How many of its rectangle's chunks have landed in a unit's ring.
const READY: CreditSlot = CreditSlot::new(2);
/// The first ring slot's word at a sender ([`freed`]).
const FIRST_FREED: u32 = 3;
/// The most chunks a ring holds: a credit word each.
pub const RING: usize = (tt_isa::dm::CREDIT_WORDS - FIRST_FREED) as usize;

/// Ring slot `n`'s word at a sender: how often its readers have freed the slot, one a unit each. A
/// word a slot, not one count of them all: a reader may free the next slots before a slower one frees
/// this, and in one count they would stand for it; no reader frees a slot again before the sender has
/// filled it.
pub(super) const fn freed(n: u32) -> CreditSlot {
    CreditSlot::new(FIRST_FREED + n)
}

/// The units at `tiles` in the orders [`Streamed::work`] may seat groups of `strips` on them: bands of tile rows, each by
/// columns, so that a group is one rectangle or two; the order of the fewest rectangles over the first
/// `seated` first. For senders `beside` the rectangles, bands with a row left free after each too, its units last.
fn orders(tiles: &[At], strips: usize, seated: usize, beside: bool) -> Vec<Vec<usize>> {
    let mut ys: Vec<u8> = tiles.iter().map(|t| t.1).collect();
    ys.sort_unstable();
    ys.dedup();
    let row = |y: u8| ys.partition_point(|&other| other < y);
    let cost = |(free, band): (usize, usize)| {
        let mut order: Vec<usize> = (0..tiles.len()).collect();
        order.sort_by_key(|&u| {
            let (x, y) = tiles[u];
            let (n, at) = (row(y) / (band + free), row(y) % (band + free));
            (at >= band, n, x, y)
        });
        let rects: usize = (order[..seated.min(order.len())].chunks_exact(strips))
            .map(|group| rectangles(tiles, group).len())
            .sum();
        (rects, order)
    };
    let bands = (0..=usize::from(beside)).flat_map(|free| (1..=ys.len()).map(move |b| (free, b)));
    let mut costed: Vec<(usize, Vec<usize>)> = bands.map(cost).collect();
    costed.sort_by_key(|c| c.0);
    costed.into_iter().map(|c| c.1).collect()
}

/// The rectangles that hold the units of `group`.
fn rectangles(tiles: &[At], group: &[usize]) -> Vec<Rect> {
    let at: Vec<At> = group.iter().map(|&u| tiles[u]).collect();
    crate::residency::rectangles(&at)
}

/// Each rectangle's sender of its own ([`Feed::Spare`]), if `seats` leaves one for every rectangle: the unit
/// next to its last corner in column or row, with no seat. NoC #1 comes into the rectangle from there, so
/// a sender's tree holds no router but its own and the rectangle's, and no two senders' trees meet
/// (`docs/learnings/silicon-operating-notes.md`, "A multicast that never ends").
fn spares(tiles: &[At], seats: &[usize], cut: &Cut) -> Option<HashMap<Rect, usize>> {
    let (seated, idle) = seats.split_at(cut.strips * cut.shape.parts * cut.shape.groups);
    let mut of: HashMap<Rect, usize> = HashMap::new();
    for rect in seated
        .chunks_exact(cut.strips)
        .flat_map(|group| rectangles(tiles, group))
    {
        let (x, y) = rect.1;
        let above = tiles.iter().filter(|t| t.0 == x && t.1 > y).min();
        let beside = tiles.iter().filter(|t| t.1 == y && t.0 > x).min();
        let sender = [above, beside].into_iter().flatten().find_map(|next| {
            let u = idle.iter().find(|&&u| tiles[u] == *next)?;
            (!of.values().any(|taken| taken == u)).then_some(*u)
        })?;
        of.insert(rect, sender);
    }
    Some(of)
}

fn refused<T>(why: impl std::fmt::Display) -> tensor::Result<T> {
    Err(TensorError::Shape(format!(
        "a weight-stream product: {why}"
    )))
}

/// The reads of `chunk`'s tiles of `B`, laid by column, into `at` a column after another: what a
/// [`record::GATHER`] of them reads, as entries of a list. The mover takes some 0.4 us a read to walk
/// that record by column, 3.3 a chunk of the 5.7 its sender has, and every unit of the group waits for
/// its sender.
fn column_reads(b: &DramTensor, chunk: &Chunk, at: u32, slot: u32) -> Vec<Entry> {
    let nt = b.grid()[1];
    let most = tt_isa::noc::niu::MAX_REQUEST_BYTES as usize / slot as usize;
    let mut reads = Vec::new();
    for j in 0..chunk.cols {
        for k in (0..chunk.count).step_by(most) {
            let from = b.placement.slot((chunk.k0 + k) * nt + chunk.j0 + j);
            let n = most.min(chunk.count - k) as u32;
            reads.push(
                words::Move {
                    op: words::MoveOp::Read,
                    channel: u32::from(from.channel().index()),
                    port: (j + k / most) as u32 % 2,
                    offset: from.offset32(),
                    l1: at + (j * chunk.count + k) as u32 * slot,
                    len: n * slot,
                }
                .encode(),
            );
        }
    }
    reads
}

/// A unit's L1 ([`place`]).
pub(super) struct Place {
    req: Arc<Requirements>,
    plan: Plan,
    a: Buf,
    ring: Buf,
    out: Buf,
    partial: Buf,
    cleared: Sem,
    loaded: Sem,
    pack: (Sem, Sem),
    done: Sem,
}

impl Place {
    fn semaphores(&self) -> Sems {
        let of = |sem| self.plan.semaphore(sem);
        Sems {
            pack: MatmulSemaphores {
                ready: of(self.pack.0),
                free: of(self.pack.1),
            },
            reload: ReloadSemaphores {
                cleared: of(self.cleared),
                loaded: of(self.loaded),
            },
            done: of(self.done),
        }
    }
}

pub(super) fn place(s: Shape, k_part: usize, slots: Slots) -> tensor::Result<Place> {
    let mut req = Requirements::new(1);
    let a = req.scratch(
        "weight-stream A",
        (s.rows * k_part) as u64 * u64::from(slots.a),
        64,
        0..1,
    );
    let chunk = (s.kq * WIDTH) as u64 * u64::from(slots.b);
    let ring = req.scratch("weight-stream B", s.ring as u64 * chunk, 64, 0..1);
    let tiles = (s.rows * WIDTH) as u64 * TILE_SLOT;
    let out = req.scratch("weight-stream out", tiles, 64, 0..1);
    let partial = req.scratch(
        "weight-stream partial",
        if s.parts > 1 { tiles } else { 64 },
        64,
        0..1,
    );
    let pack = MatmulSemaphores::declare(&mut req, 0..1);
    let cleared = req.semaphore("weight-stream cleared", 0, 0..1);
    let loaded = req.semaphore("weight-stream loaded", 0, 0..1);
    let done = req.semaphore("weight-stream done", 0, 0..1);
    let plan = req
        .plan(crate::l1::arena())
        .or_else(|e| refused(format!("{s:?} over {k_part} K tiles: {e}")))?;
    Ok(Place {
        req: Arc::new(req),
        plan,
        a,
        ring,
        out,
        partial,
        cleared,
        loaded,
        pack,
        done,
    })
}

/// A product to stream: what is multiplied, how it is cut and what is made of it.
#[derive(Clone, Copy)]
pub struct Streamed<'a> {
    pub a: &'a DramTensor,
    pub b: &'a DramTensor,
    pub shape: Shape,
    pub feed: Feed,
    pub fidelity: Fidelity,
    /// The result's element, F32, BF16 or BFP8, and how a BF16 one is rounded.
    pub out: ResultAs,
}

impl Streamed<'_> {
    /// The product on the units at `tiles`, written into `into` where that is its result's shape and
    /// format: the units of a group together, a part of `K` after another, a strip a unit.
    pub(crate) fn work(
        self,
        alloc: &mut DramAlloc,
        tiles: &[At],
        into: Option<&DramTensor>,
    ) -> tensor::Result<Work> {
        self.placed_work(alloc, tiles, into).map(|(work, _)| work)
    }

    /// Whether the product can be cut so on the units at `tiles`: nothing is built.
    pub(crate) fn fits(&self, tiles: &[At]) -> bool {
        self.cut(tiles).is_ok_and(|(_, cut)| {
            crate::l1::unnoted(|| place(self.shape, cut.k_part, cut.slots)).is_ok()
                && self.seated(tiles, &cut).is_some()
        })
    }

    /// [`Streamed::work`], and where it lies in its units' L1.
    pub(crate) fn placed_work(
        self,
        alloc: &mut DramAlloc,
        tiles: &[At],
        into: Option<&DramTensor>,
    ) -> tensor::Result<(Work, Placed)> {
        let out = tensor::dense_product_out(self.out, "a weight-stream product")?;
        let (route, cut) = self.cut(tiles)?;
        let place = place(self.shape, cut.k_part, cut.slots)?;
        let c = self.result(alloc, result_elem(out), into)?;
        let Some((seats, spares)) = self.seated(tiles, &cut) else {
            return refused("no idle unit beside each rectangle to send to it");
        };
        let lists = Lists {
            product: self,
            out,
            cut,
            seats,
            spares,
            tiles,
            at: Addresses::of(&place),
            formats: gather_formats(route),
            a_ref: self.a.tensor_ref(),
            b_ref: self.b.tensor_ref(),
            b_by_column: self.b.placement.layout() == tensor::Layout::ByColumn,
            c: &c,
            probe: PROBE.get().unwrap_or_default(),
        };
        let mut kernels = Kernels {
            route,
            fidelity: self.fidelity,
            sems: place.semaphores(),
            init: place.plan.semaphore_init(),
            made: HashMap::new(),
        };
        let mut jobs: Vec<Job> = vec![Vec::new(); tiles.len()];
        for g in 0..self.shape.groups {
            for p in 0..self.shape.parts {
                for r in 0..cut.strips {
                    let unit = lists.unit(g, p, r);
                    unit.push_chunks(&mut kernels, &mut jobs[lists.seat(g, p, r)]);
                    if let Some(sender) = unit.sender_of_its_own() {
                        jobs[lists.spares[&unit.rect]].push(sender.sends_alone());
                    }
                }
            }
        }
        BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let desc = crate::graph::OpDesc::new("weight-stream matmul", [self.a, self.b], [&c]);
        let l1 = Placed::new(place.req, place.plan, 0);
        Ok((Work { out: c, jobs, desc }, l1))
    }

    /// The units at `tiles` in the order the product's strips, parts and groups take them, and each
    /// rectangle's sender of its own, if it has any.
    fn seated(&self, tiles: &[At], cut: &Cut) -> Option<(Vec<usize>, HashMap<Rect, usize>)> {
        let Shape { parts, groups, .. } = self.shape;
        let (seated, beside) = (cut.strips * parts * groups, self.feed == Feed::Spare);
        orders(tiles, cut.strips, seated, beside)
            .into_iter()
            .find_map(|seats| {
                let spares = match self.feed {
                    Feed::Spare => spares(tiles, &seats, cut)?,
                    Feed::Own | Feed::Stream => HashMap::new(),
                };
                Some((seats, spares))
            })
    }

    /// How the operands reach `Src`, and the numbers its shape comes to. Refused where a unit's chunks
    /// could not run in step with its group's and its partners'.
    fn cut(&self, tiles: &[At]) -> tensor::Result<(SrcRoute, Cut)> {
        let Streamed { a, b, shape: s, .. } = *self;
        let ([mt, kt], [kb, nt]) = (a.grid(), b.grid());
        if kt != kb || a.cols != b.rows {
            return refused(format!("{}x{} by {}x{}", a.rows, a.cols, b.rows, b.cols));
        }
        let Some(route) = SrcRoute::edges(a.format(), b.format()) else {
            return refused("no route for its formats");
        };
        if pair_order().resolve(route.src_formats()) != PairOrder::Tiles {
            return refused("its formats are not unpacked whole");
        }
        if !(1..=ROWS).contains(&s.rows)
            || s.kq == 0
            || !(1..=PARTS).contains(&s.parts)
            || s.groups == 0
            || s.ring < 2
        {
            return refused(format!("{s:?}"));
        }
        let strips = mt.div_ceil(s.rows);
        let units = strips * s.parts * s.groups;
        if self.feed != Feed::Own && !(3..=RING).contains(&s.ring) {
            return refused(format!("{strips} strips over a ring of {} chunks", s.ring));
        }
        let chunk = (s.kq * WIDTH) as u64 * u64::from(route.slots().b);
        if self.feed != Feed::Own && chunk > u64::from(MCAST_LEN_MAX) {
            return refused(format!("chunks of {chunk} bytes, past one multicast's"));
        }
        if units > tiles.len() {
            return refused(format!("{units} units of {}", tiles.len()));
        }
        if !even(nt, s.groups) {
            return refused(format!("{nt} columns in {} groups", s.groups));
        }
        let k_part = kt.div_ceil(s.parts);
        let mut cut = Cut {
            shape: s,
            slots: route.slots(),
            grid: [mt, kt, nt],
            strips,
            k_part,
            chunks: 0,
            subblocks: 0,
        };
        cut.chunks = cut.inner(0).len().div_ceil(s.kq);
        cut.subblocks = cut.columns(0).len().div_ceil(WIDTH);
        if (0..s.parts).any(|p| cut.inner(p).len().div_ceil(s.kq) != cut.chunks)
            || (s.parts > 1 && cut.chunks < 3)
            // The packer runs two chunks ahead of NC, and a unit has one slot for its results.
            || (cut.subblocks > 1 && cut.chunks < 2)
        {
            return refused(format!(
                "{kt} K tiles in {} parts of {}-tile chunks",
                s.parts, s.kq
            ));
        }
        Ok((route, cut))
    }

    /// The tensor of `elem` the product is written to.
    fn result(
        &self,
        alloc: &mut DramAlloc,
        elem: Elem,
        into: Option<&DramTensor>,
    ) -> tensor::Result<DramTensor> {
        let (rows, cols) = (self.a.rows, self.b.cols);
        match into {
            Some(t) if [t.rows, t.cols] == [rows, cols] && t.elem == elem => Ok(t.alias()),
            Some(t) => refused(format!(
                "its result into a [{}, {}] {:?}",
                t.rows, t.cols, t.elem
            )),
            None => DramTensor::alloc_elem(alloc, rows, cols, elem),
        }
    }
}

/// A [`Shape`] over a product's tiles.
#[derive(Clone, Copy)]
struct Cut {
    shape: Shape,
    slots: Slots,
    /// The product's `[m, k, n]` in tiles.
    grid: [usize; 3],
    /// Strips of `A`, a unit each in every group and part.
    strips: usize,
    /// The most `K` tiles of a part.
    k_part: usize,
    /// Chunks a subblock takes, and subblocks a unit makes.
    chunks: usize,
    subblocks: usize,
}

impl Cut {
    /// The result's columns group `g` makes.
    fn columns(&self, g: usize) -> Range<usize> {
        let (nt, groups) = (self.grid[2], self.shape.groups);
        g * nt / groups..(g + 1) * nt / groups
    }

    /// The `K` tiles of part `p`.
    fn inner(&self, p: usize) -> Range<usize> {
        let kt = self.grid[1];
        (p * self.k_part).min(kt)..((p + 1) * self.k_part).min(kt)
    }
}

/// Where a unit's operands and results lie in its L1.
#[derive(Clone, Copy)]
struct Addresses {
    a: u32,
    ring: u32,
    out: u32,
    partial: u32,
}

impl Addresses {
    fn of(place: &Place) -> Self {
        let [a, ring, out, partial] =
            [place.a, place.ring, place.out, place.partial].map(|b| place.plan.addr(b));
        Addresses {
            a,
            ring,
            out,
            partial,
        }
    }
}

/// The kernels of a product's chunks, each made once: `None` is one that does nothing
/// ([`super::Probe::empty`]).
struct Kernels {
    route: SrcRoute,
    fidelity: Fidelity,
    sems: Sems,
    init: Vec<SemaphoreInit>,
    made: HashMap<Option<ChunkCode>, Programs>,
}

impl Kernels {
    /// `code` after `read` and before `write`, at the end of `job`.
    fn push(&mut self, job: &mut Job, reads: &'static str, code: Option<ChunkCode>, moves: Moves) {
        let (sems, route, fidelity) = (self.sems, self.route, self.fidelity);
        let make = || chunk_programs(code, sems, route, fidelity);
        let programs = self.made.entry(code).or_insert_with(make).clone();
        let names = ListNames {
            reads,
            writes: "weight-stream write",
        };
        push_chunk(job, names, moves.read, (programs, &self.init), moves.write);
    }
}

/// What a unit's movers do around one kernel: B before it, NC after it.
#[derive(Default)]
struct Moves {
    read: Vec<Entry>,
    write: Vec<Entry>,
}

impl Moves {
    /// Lists that move nothing: a kernel has one on both sides.
    fn none() -> Self {
        Moves {
            read: vec![IDLE],
            write: vec![IDLE],
        }
    }

    /// A list with nothing in it as one entry that does nothing.
    fn filled(mut self) -> Self {
        for list in [&mut self.read, &mut self.write] {
            if list.is_empty() {
                list.push(IDLE);
            }
        }
        self
    }
}

/// What every unit's lists are made from.
struct Lists<'a> {
    product: Streamed<'a>,
    /// What the last kernel of a subblock packs.
    out: Out,
    cut: Cut,
    /// The units in the order of [`orders`] they are seated in, and each one's tile.
    seats: Vec<usize>,
    /// The unit that sends to each rectangle and computes nothing ([`Feed::Spare`]).
    spares: HashMap<Rect, usize>,
    tiles: &'a [At],
    at: Addresses,
    /// The formats of a gather's operands.
    formats: GatherWord,
    a_ref: TensorRef,
    b_ref: TensorRef,
    b_by_column: bool,
    c: &'a DramTensor,
    probe: Probe,
}

impl Lists<'_> {
    /// The unit of strip `r`, part `p` of `K` and group `g`.
    fn seat(&self, g: usize, p: usize, r: usize) -> usize {
        self.seats[r + self.cut.strips * (p + self.cut.shape.parts * g)]
    }

    fn unit(&self, g: usize, p: usize, r: usize) -> Unit<'_> {
        let tile = |r: usize| self.tiles[self.seat(g, p, r)];
        let me = tile(r);
        let group: Vec<At> = (0..self.cut.strips).map(tile).collect();
        let holds = |(a, b): &Rect| (a.0..=b.0).contains(&me.0) && (a.1..=b.1).contains(&me.1);
        let rect = crate::residency::rectangles(&group)
            .into_iter()
            .find(holds)
            .expect("the group's rectangles hold its units");
        let (first, last) = rect;
        let within = (last.0 - first.0 + 1) as usize * (last.1 - first.1 + 1) as usize;
        let (sender, readers) = match self.spares.get(&rect) {
            Some(&spare) => (self.tiles[spare], within),
            None => (last, within - 1),
        };
        let i0 = r * self.cut.shape.rows;
        Unit {
            of: self,
            g,
            p,
            r,
            rows: i0..(i0 + self.cut.shape.rows).min(self.cut.grid[0]),
            me,
            rect,
            sender,
            readers,
        }
    }

    /// Where chunk `c` of a stream lies in its unit's ring.
    fn ring_slot(&self, c: usize) -> u32 {
        let s = self.cut.shape;
        self.at.ring + ((c % s.ring) * s.kq * WIDTH) as u32 * self.cut.slots.b
    }
}

/// The unit that runs strip `r` over part `p` of `K` for group `g`.
struct Unit<'l> {
    of: &'l Lists<'l>,
    g: usize,
    p: usize,
    r: usize,
    /// Its strip's tile rows.
    rows: Range<usize>,
    me: At,
    /// The rectangle of its group it is in. Each has its own sender, at its last corner or beyond it
    /// ([`spares`]). NoC #1 moves data to lower columns and rows, so a multicast from there stays in its
    /// rectangle; from any other tile it goes round the grid through the other groups' and waits for
    /// theirs.
    rect: Rect,
    sender: At,
    /// How many units its rectangle's sender sends to.
    readers: usize,
}

/// Chunk `c` of a unit's stream: chunk `q` of subblock `n`, which is the tiles of `B` in `cols` columns
/// from `j0` and `count` `K` tiles from `k0`.
#[derive(Clone, Copy)]
struct Chunk {
    c: usize,
    n: usize,
    q: usize,
    j0: usize,
    cols: usize,
    k0: usize,
    count: usize,
}

impl Unit<'_> {
    fn chunk(&self, c: usize) -> Chunk {
        let cut = &self.of.cut;
        let (n, q) = (c / cut.chunks, c % cut.chunks);
        let (columns, inner) = (cut.columns(self.g), cut.inner(self.p));
        let (j0, k0) = (columns.start + n * WIDTH, inner.start + q * cut.shape.kq);
        Chunk {
            c,
            n,
            q,
            j0,
            cols: WIDTH.min(columns.end - j0),
            k0,
            count: cut.shape.kq.min(inner.end - k0),
        }
    }

    fn total(&self) -> usize {
        self.of.cut.subblocks * self.of.cut.chunks
    }

    fn sends(&self) -> bool {
        self.of.product.feed != Feed::Own && self.me == self.sender
    }

    /// The spare unit that sends to this one's rectangle, from the rectangle's last corner.
    fn sender_of_its_own(&self) -> Option<Unit<'_>> {
        let spare = self.of.product.feed == Feed::Spare && self.me == self.rect.1;
        spare.then(|| Unit {
            me: self.sender,
            rows: self.rows.clone(),
            ..*self
        })
    }

    /// All a spare sender does: every chunk read, then sent, the next read meanwhile.
    fn sends_alone(&self) -> Step {
        let batch = |c| {
            let chunk = self.chunk(c);
            let mut write = self.spread(&chunk);
            if c + 1 == self.total() {
                self.clear_sent(&mut write);
            }
            let read = self.fetch(&chunk, self.strip_at(&chunk));
            TransferBatch { read, write }
        };
        Step::Transfer {
            what: "weight-stream send",
            depth: 2,
            batches: (0..self.total()).map(batch).collect(),
        }
    }

    /// Whether its result is the product's, not a partial for the unit of the next part.
    fn makes_the_product(&self) -> bool {
        self.p + 1 == self.of.cut.shape.parts
    }

    /// The unit of part `p` that has the same strip and columns.
    fn partner(&self, p: usize) -> At {
        self.of.tiles[self.of.seat(self.g, p, self.r)]
    }

    /// Where `chunk`'s first tile of the strip lies.
    fn strip_at(&self, chunk: &Chunk) -> u32 {
        let cut = &self.of.cut;
        let before = (chunk.k0 - cut.inner(self.p).start) * cut.shape.rows;
        self.of.at.a + before as u32 * cut.slots.a
    }

    /// Every chunk of its stream as a gather, a kernel and a writer's list, at the end of `job`.
    fn push_chunks(&self, kernels: &mut Kernels, job: &mut Job) {
        let probe = self.of.probe;
        for c in 0..self.total() {
            let chunk = self.chunk(c);
            let (moves, code) = (self.moves(&chunk).filled(), self.code(&chunk));
            let gather = match chunk.q {
                0 => "weight-stream gather",
                _ => HELD,
            };
            if probe.cut && chunk.count > 1 {
                let [head, tail] = self.halves(&chunk, code);
                let before = Moves {
                    read: moves.read,
                    ..Moves::none()
                };
                let after = Moves {
                    write: moves.write,
                    ..Moves::none()
                };
                kernels.push(job, gather, Some(head), before);
                kernels.push(job, HELD, Some(tail), after);
            } else {
                kernels.push(job, gather, Some(code), moves);
            }
            for _ in 0..probe.empty {
                kernels.push(job, HELD, None, Moves::none());
            }
        }
    }

    fn code(&self, chunk: &Chunk) -> ChunkCode {
        let Lists { cut, at, probe, .. } = self.of;
        let out = match self.makes_the_product() {
            true => self.of.out,
            false => Out::Fp32,
        };
        ChunkCode {
            rows: self.rows.len(),
            cols: chunk.cols,
            count: if probe.one_tile { 1 } else { chunk.count },
            a_at: self.strip_at(chunk),
            b_at: self.of.ring_slot(chunk.c),
            laid: chunk.count,
            b_by_column: self.of.b_by_column,
            setup: chunk.q == 0 || !probe.no_setup,
            first: (chunk.q == 0).then_some(match self.p {
                0 => Start::Zero,
                _ => Start::Partial(at.partial),
            }),
            last: (chunk.q + 1 == cut.chunks).then_some((out, at.out)),
        }
    }

    /// `code` in two kernels over the same slots ([`super::Probe::cut`]).
    fn halves(&self, chunk: &Chunk, code: ChunkCode) -> [ChunkCode; 2] {
        let slots = self.of.cut.slots;
        let one = chunk.count / 2;
        let down = match self.of.b_by_column {
            true => 1,
            false => chunk.cols,
        };
        let head = ChunkCode {
            count: one,
            last: None,
            ..code
        };
        let tail = ChunkCode {
            count: chunk.count - one,
            a_at: code.a_at + one as u32 * slots.a,
            b_at: code.b_at + (one * down) as u32 * slots.b,
            setup: !self.of.probe.no_setup,
            first: None,
            ..code
        };
        [head, tail]
    }

    /// What the movers do around `chunk`'s kernel.
    fn moves(&self, chunk: &Chunk) -> Moves {
        let (product, probe) = (&self.of.product, self.of.probe);
        let mut moves = Moves::default();
        let a_at = self.strip_at(chunk);
        if chunk.n == 0 && !probe.no_strip {
            let strip = self.gather(GatherFlags::B_RESIDENT, chunk, a_at);
            moves.read.extend(strip);
        }
        match product.feed {
            Feed::Own if probe.skips(probe.no_read, chunk.c) => {}
            Feed::Own => {
                let own = self.gather(GatherFlags::A_RESIDENT, chunk, a_at);
                moves.read.extend(own);
            }
            Feed::Stream | Feed::Spare if self.sends() => {
                for c in self.opened(chunk) {
                    self.send(&self.chunk(c), a_at, &mut moves);
                }
            }
            Feed::Stream | Feed::Spare => {
                // The first ones too: a unit may come to the op after its sender does.
                let freed = self
                    .opened(chunk)
                    .map(|c| self.freed(c).add(self.sender, 1));
                moves.read.extend(freed);
                moves.read.push(READY.wait(chunk.c as u32 + 1));
            }
        }
        if self.p > 0 {
            self.take_partial(chunk, &mut moves.read);
        }
        if chunk.q + 1 == self.of.cut.chunks {
            if self.makes_the_product() {
                self.write_result(chunk, &mut moves.write);
            } else {
                self.hand_on(chunk, &mut moves.write);
            }
            if chunk.c + 1 == self.total() {
                self.clear_words(&mut moves.write);
            }
        }
        moves
    }

    /// The gather of `chunk` less the operand whose flag is `resident`: its rows of the strip, to
    /// `a_at`, or its tiles of `B`, to their ring slot.
    fn gather(&self, resident: GatherFlags, chunk: &Chunk, a_at: u32) -> [Entry; 5] {
        let (mut a, mut b) = (self.of.a_ref, self.of.b_ref);
        a.first += chunk.k0 as u32;
        b.first += (chunk.k0 * self.of.cut.grid[2]) as u32;
        let (a, mut b) = (a.encode(), b.encode());
        if self.of.b_by_column {
            record::RefMarks::L1_BY_COLUMN.add_to(&mut b[0]);
        }
        let head = record::Gather {
            op: record::GatherOp::Gather,
            word: self.of.formats.with(resident).with_kt(chunk.count as u32),
            a_at,
            b_at: self.of.ring_slot(chunk.c),
            i0: self.rows.start as u32,
            rows: self.rows.len() as u32,
            j0: chunk.j0 as u32,
            cols: chunk.cols as u32,
        }
        .encode();
        [head, a[0], a[1], b[0], b[1]]
    }

    /// The chunks whose ring slots are free once `chunk`'s list runs: its reserve says that the kernel is
    /// done with the chunk two back, whose slot is that of the chunk `ring` after it. At the first, every
    /// slot but one.
    fn opened(&self, chunk: &Chunk) -> Range<usize> {
        let next = chunk.c + self.of.cut.shape.ring - 2;
        let from = if chunk.c == 0 { 0 } else { next };
        from..(next + 1).min(self.total())
    }

    /// The word a sender counts the frees of chunk `c`'s slot in.
    fn freed(&self, c: usize) -> CreditSlot {
        freed((c % self.of.cut.shape.ring) as u32)
    }

    /// The sender's part of `chunk`: read into its ring slot, and sent from the head of the same chunk's
    /// writes, which run a chunk ahead of the kernel's. `a_at` is what its gather names and never reads.
    fn send(&self, chunk: &Chunk, a_at: u32, moves: &mut Moves) {
        moves.read.push(transfer(Action::Reserve));
        moves.read.extend(self.fetch(chunk, a_at));
        moves.read.push(transfer(Action::Push));
        moves.write.push(transfer(Action::Wait));
        moves.write.extend(self.spread(chunk));
        moves.write.push(transfer(Action::Pop));
    }

    /// `chunk` from GDDR into its ring slot here.
    fn fetch(&self, chunk: &Chunk, a_at: u32) -> Vec<Entry> {
        let Lists { product, probe, .. } = self.of;
        if probe.skips(probe.no_read, chunk.c) {
            Vec::new()
        } else if self.of.b_by_column {
            let slot = self.of.ring_slot(chunk.c);
            column_reads(product.b, chunk, slot, self.of.cut.slots.b)
        } else {
            self.gather(GatherFlags::A_RESIDENT, chunk, a_at).to_vec()
        }
    }

    /// `chunk` from its ring slot here to the rectangle's, once every reader has freed that, and the
    /// count that says so.
    fn spread(&self, chunk: &Chunk) -> Vec<Entry> {
        let (probe, bytes_a_tile) = (self.of.probe, self.of.cut.slots.b);
        let slot = self.of.ring_slot(chunk.c);
        let frees = (chunk.c / self.of.cut.shape.ring + 1) * self.readers;
        let mut write = vec![self.freed(chunk.c).wait(frees as u32)];
        // Its own tile alone is no multicast.
        let alone = self.readers == 0;
        if !alone && !probe.skips(probe.no_data, chunk.c) {
            let bytes = (chunk.cols * chunk.count) as u32 * bytes_a_tile;
            let misrouted = MISROUTE.on();
            let to = slot + u32::from(misrouted) * bytes_a_tile;
            write.push(READY.tell_after(self.rect, slot, to, bytes));
            return write;
        }
        write.push(READY.add(self.me, 1));
        if !alone {
            write.push(READY.show(self.rect));
        }
        write
    }

    /// The reads' part of a partial handed on by the unit of the part before: its slots are free as the op
    /// starts, then once the chunk that loaded from them is consumed, two chunks on by the input stream's
    /// two batches.
    fn take_partial(&self, chunk: &Chunk, read: &mut Vec<Entry>) {
        let more = chunk.n + 1 < self.of.cut.subblocks;
        if chunk.c == 0 || (chunk.q == 2 && more) {
            read.push(TAKEN.add(self.partner(self.p - 1), 1));
        }
        if chunk.q == 0 {
            read.push(SENT.wait(chunk.n as u32 + 1));
        }
    }

    /// `chunk`'s subblock as a partial, to the unit of the next part.
    fn hand_on(&self, chunk: &Chunk, write: &mut Vec<Entry>) {
        let (to, at) = (self.partner(self.p + 1), self.of.at);
        write.push(TAKEN.wait(chunk.n as u32 + 1));
        let bytes = (self.rows.len() * chunk.cols) as u32 * SLOT_BYTES;
        write.extend(copy_to(to, at.out, at.partial, bytes));
        write.push(SENT.add(to, 1));
    }

    /// `chunk`'s subblock to its tiles of the product.
    fn write_result(&self, chunk: &Chunk, write: &mut Vec<Entry>) {
        let (out, from) = (self.of.out, self.of.at.out);
        let (i0, rows, cols) = (self.rows.start, self.rows.len(), chunk.cols);
        if out == Out::Bfp8 {
            // Slots no record names (`TensorRef::slot`): a write a tile.
            let tile = out_tile(out);
            write.extend((0..rows * cols).map(|t| {
                let to = self.of.c.tile(i0 + t / cols, chunk.j0 + t % cols);
                words::Move {
                    op: words::MoveOp::Write,
                    channel: u32::from(to.channel().index()),
                    port: 0,
                    offset: to.offset32() + tile.l1_data(),
                    l1: slot(from, t) + tile.l1_data(),
                    len: tile.data_bytes() as u32,
                }
                .encode()
            }));
            return;
        }
        write.push(
            record::Scatter {
                out_at: from + SLOT_DATA,
                stride: SLOT_BYTES,
                i0: i0 as u32,
                rows: rows as u32,
                j0: chunk.j0 as u32,
                cols: cols as u32,
            }
            .encode(),
        );
        write.extend(self.of.c.tensor_ref().encode());
    }

    /// The credit words it counted in back to zero.
    fn clear_words(&self, write: &mut Vec<Entry>) {
        let mut counts = Vec::new();
        if self.p > 0 {
            counts.push((SENT, self.of.cut.subblocks));
        }
        if !self.makes_the_product() {
            counts.push((TAKEN, self.of.cut.subblocks));
        }
        if self.of.product.feed != Feed::Own {
            counts.push((READY, self.total()));
        }
        self.take_all(counts, write);
        if self.sends() {
            self.clear_frees(write);
        }
    }

    /// A spare sender's words back to zero.
    fn clear_sent(&self, write: &mut Vec<Entry>) {
        self.take_all(vec![(READY, self.total())], write);
        self.clear_frees(write);
    }

    /// The frees a sender counted back to zero.
    fn clear_frees(&self, write: &mut Vec<Entry>) {
        let ring = self.of.cut.shape.ring;
        let chunks = |slot: usize| (self.total() + ring - 1 - slot) / ring;
        let frees = (0..ring).map(|k| (self.freed(k), chunks(k) * self.readers));
        self.take_all(frees.collect(), write);
    }

    fn take_all(&self, counts: Vec<(CreditSlot, usize)>, write: &mut Vec<Entry>) {
        let counted = counts.into_iter().filter(|c| c.1 > 0);
        write.extend(counted.map(|(word, n)| word.take(self.me, n as u32)));
    }
}
