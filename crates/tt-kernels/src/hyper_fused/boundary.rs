//! A hyper-connection's boundary of a few rows as one op: a block's output written to the streams and the
//! next block's input read from them.
//!
//! Every unit has the same few columns of tiles of every stream ([`Cut`]), so the mean over the streams
//! stays on it. What runs over all columns -- each stream's sum of squares, and the products with `down`
//! and `inject` -- it makes its part of, and the parts are added up while the op runs, in two rounds of
//! [`crate::hub_sums`]: the streams' inverses, then `silu(down / S)` and the next weights. The last go
//! to GDDR from their hub.
//!
//! The sums' order is the parts', not the columns', so the bits are not those of the ops it stands for:
//! for the performance contract (`docs/adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md`).

use std::ops::Range;
use std::sync::Arc;

use tt_isa::dm::TILE_SLOT;
use tt_isa::format::TileFormat;
use tt_isa::noc::niu::MAX_REQUEST_BYTES;

use self::kernels::{Mix, Normalise, Span, Squash, Write};
use super::Residual;
use crate::between_units::At;
use crate::hub_sums::{Crew, SumSlots};
use crate::job::{push_chunk, read_bytes, read_run, slot, write_run, Entry, ListNames};
use crate::l1::{Placed, Requirements};
use crate::matmul::{Arithmetic, Fidelity, MatmulSemaphores, PackLayout, ResidentBlock, SrcRoute};
use crate::probe::Switch;
use crate::runtime::SemaphoreInit;
use crate::sandwich::{one_list, HALF_ROWS};
use crate::sfpu::kernel::SfpuSemaphores;
use crate::sfpu::reduce;
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError};

mod kernels;

/// The parts a boundary is cut into at most: a part more adds to every sum, and one of these holds its
/// weights and has its arithmetic done while the sums are on their way.
const PARTS_MAX: usize = 32;

/// What a boundary reads.
#[derive(Clone, Copy)]
pub(crate) struct Boundary<'a> {
    /// `[t, S H]`.
    pub(crate) x: &'a DramTensor,
    /// `[t, H]` and `[t, S]`.
    pub(crate) write: Residual<'a>,
    /// `[1, S H]`, and the norm's epsilon.
    pub(crate) scale: (&'a DramTensor, f32),
    /// `[S H, R]`, `[R, S H]` and `[S H, S]`.
    pub(crate) down: &'a DramTensor,
    pub(crate) up: &'a DramTensor,
    pub(crate) inject: &'a DramTensor,
    pub(crate) streams: usize,
    /// How the products with `down` and `inject`, and with `up`, are made.
    pub(crate) how: [Arithmetic; 2],
}

/// A boundary's results, each `[t, _]`, and the units its jobs are for.
pub(crate) struct BoundaryWork {
    pub(crate) x_next: DramTensor,
    pub(crate) mixed: DramTensor,
    pub(crate) w_next: DramTensor,
    pub(crate) jobs: Vec<Job>,
    pub(crate) desc: crate::graph::OpDesc,
}

/// A gate's negative control: the hubs of the second round leave the last part out.
static DROP_PART: Switch = Switch::off();

/// Whether a boundary's second round of sums leaves its last part out (a gate's negative control).
/// **Results wrong.** Read as an op is built.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_boundary_drop_part(on: bool) {
    DROP_PART.set(on);
}

/// The sizes of a hyper-connection's boundary: `rows` rows of `streams` streams of `hidden` columns, read
/// through a bottleneck of `low`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryShape {
    pub rows: usize,
    pub streams: usize,
    pub hidden: usize,
    pub low: usize,
}

impl BoundaryShape {
    /// How many units that read each other's L1 (`Session::linked_units`) it takes as one op
    /// (`Session::hyper_boundary`). `None` where it is not one.
    pub fn units(self) -> Option<usize> {
        Cut::takes(self).map(|cut| cut.parts + cut.sums() + 1)
    }

    /// Whether its one op has room for weights of these formats: `down`'s and `inject`'s, and `up`'s.
    pub fn fits(self, weights: [TileFormat; 2]) -> bool {
        let Some(cut) = Cut::takes(self) else {
            return false;
        };
        let routes = weights.map(|weight| SrcRoute::edges(TileFormat::FP32, weight));
        let [Some(narrow), Some(wide)] = routes else {
            return false;
        };
        // The fidelity of the longest programs.
        let how = [narrow, wide].map(|route| Arithmetic::from((route, Fidelity::HiFi4)));
        Slots::plan(&cut, how.map(|how| how.route.b_slot()))
            .is_some_and(|at| matches!(PartKernels::of(&cut, &at, how), Ok(Some(_))))
    }
}

/// How a boundary is cut, in tiles.
struct Cut {
    rows: u32,
    streams: usize,
    /// A stream's tile columns, and how many of them a part has.
    wide: usize,
    cols: usize,
    parts: usize,
    /// The bottleneck's tile columns.
    low: usize,
}

impl Cut {
    fn of(b: &Boundary<'_>) -> Result<Option<Self>> {
        let &Boundary {
            x,
            write: Residual { y, w },
            scale: (scale, _),
            down,
            up,
            inject,
            streams,
            how,
        } = b;
        let (rows, width) = (x.rows, x.cols);
        let narrow = down.cols;
        let sound = rows > 0
            && streams > 0
            && width % (32 * streams) == 0
            && width > 0
            && narrow > 0
            && narrow % 32 == 0
            && [y.rows, y.cols] == [rows, width / streams]
            && [w.rows, w.cols] == [rows, streams]
            && [scale.rows, scale.cols] == [1, width]
            && down.rows == width
            && [up.rows, up.cols] == [narrow, width]
            && [inject.rows, inject.cols] == [width, streams];
        if !sound {
            let of = [x, y, w, scale, down, up, inject].map(|t| [t.rows, t.cols]);
            return Err(TensorError::Shape(format!(
                "a boundary of {streams} streams from {of:?}"
            )));
        }
        for t in [x, y, w, scale] {
            t.expect("a boundary", Elem::F32)?;
        }
        for (t, of) in [(down, 0), (inject, 0), (up, 1)] {
            let want = how[of].route.packed_b().map_or(Elem::F32, Elem::Packed);
            t.expect("a boundary's weights", want)?;
        }
        let shape = BoundaryShape {
            rows,
            streams,
            hidden: width / streams,
            low: narrow,
        };
        let unpacked = how.iter().all(|how| how.route.packed_a().is_none());
        Ok(Cut::takes(shape).filter(|_| unpacked))
    }

    /// `None` for a shape it does not take.
    fn takes(shape: BoundaryShape) -> Option<Self> {
        let BoundaryShape {
            rows,
            streams,
            hidden,
            low,
        } = shape;
        let whole = |cols: usize| cols > 0 && cols % 32 == 0;
        if !whole(hidden) || !whole(low) {
            return None;
        }
        let wide = hidden / 32;
        let cols = wide.div_ceil(PARTS_MAX);
        let takes = (1..=HALF_ROWS as usize).contains(&rows)
            && (1..=32).contains(&streams)
            && wide % cols == 0
            && wide / cols > 1;
        takes.then_some(Cut {
            rows: rows as u32,
            streams,
            wide,
            cols,
            parts: wide / cols,
            low: low / 32,
        })
    }

    /// The first round's sums, and of the second's those that go to the parts.
    fn rounds(&self) -> [Range<usize>; 2] {
        [0..self.streams, self.streams..self.streams + self.low]
    }

    /// Every sum: the two rounds' and the next weights', which is the last.
    fn sums(&self) -> usize {
        self.streams + self.low + 1
    }

    /// The tiles a part has of the streams.
    fn tiles(&self) -> usize {
        self.streams * self.cols
    }

    /// The tile columns of the streams that are part `p`'s, in the order it has them.
    fn columns(&self, p: usize) -> impl Iterator<Item = Range<usize>> + '_ {
        (0..self.streams).map(move |s| {
            let first = s * self.wide + p * self.cols;
            first..first + self.cols
        })
    }
}

/// Where a part's, a hub's and the root's tiles lie.
struct Slots {
    x: u32,
    y: u32,
    w: u32,
    scale: u32,
    xn: u32,
    logits: u32,
    mixed: u32,
    /// A part's own of every sum.
    own: u32,
    /// The columns of `down` and `inject`, then those of `up`.
    down: u32,
    up: u32,
    sums: SumSlots,
    sfpu: SfpuSemaphores,
    hub: reduce::ReduceSemaphores,
    product: MatmulSemaphores,
    init: Vec<SemaphoreInit>,
}

impl Slots {
    /// `None` where L1 has no room.
    fn plan(cut: &Cut, b_slots: [u32; 2]) -> Option<Self> {
        // A part's, and a hub's or the root's: no unit is both, so they may lie over one another.
        const PART: Range<u32> = 0..1;
        const HUB: Range<u32> = 1..2;
        let mut req = Requirements::new(2);
        let tiles = cut.tiles();
        for (name, slots, unit) in [
            ("boundary streams", tiles, PART),
            ("boundary y", cut.cols, PART),
            ("boundary weights", 1, PART),
            ("boundary scale", tiles, PART),
            ("boundary normed", tiles, PART),
            ("boundary logits", tiles, PART),
            ("boundary mixed", cut.cols, PART),
            ("boundary own", cut.sums(), PART),
            ("boundary sums", cut.sums(), PART),
            ("boundary arrived", cut.parts.div_ceil(2), HUB),
            ("boundary made", 1, HUB),
            ("boundary gathered", cut.sums(), HUB),
        ] {
            req.scratch(name, slots as u64 * TILE_SLOT, tt_isa::dram::ALIGN, unit);
        }
        let [down, up] = b_slots.map(u64::from);
        for (name, bytes) in [
            ("boundary down", ((cut.low + 1) * tiles) as u64 * down),
            ("boundary up", (cut.low * tiles) as u64 * up),
        ] {
            req.scratch(name, bytes, tt_isa::dram::ALIGN, PART);
        }
        for (name, start) in [
            ("boundary unpacked", 0),
            ("boundary computed", 0),
            ("boundary free", 1),
            ("boundary packed", 1),
        ] {
            req.semaphore(name, start, 0..2);
        }
        let product = MatmulSemaphores::declare(&mut req, 0..2);
        let req = Arc::new(req);
        let plan = req.plan(crate::l1::arena()).ok()?;
        let product = MatmulSemaphores::planned(&plan, product);
        let l1 = Placed::new(req, plan, 0);
        let sfpu = SfpuSemaphores {
            unpacked: l1.semaphore("boundary unpacked"),
            computed: l1.semaphore("boundary computed"),
            free: l1.semaphore("boundary free"),
        };
        Some(Slots {
            x: l1.addr("boundary streams"),
            y: l1.addr("boundary y"),
            w: l1.addr("boundary weights"),
            scale: l1.addr("boundary scale"),
            xn: l1.addr("boundary normed"),
            logits: l1.addr("boundary logits"),
            mixed: l1.addr("boundary mixed"),
            own: l1.addr("boundary own"),
            down: l1.addr("boundary down"),
            up: l1.addr("boundary up"),
            sums: SumSlots {
                arrived: l1.addr("boundary arrived"),
                made: l1.addr("boundary made"),
                gathered: l1.addr("boundary gathered"),
                sums: l1.addr("boundary sums"),
            },
            sfpu,
            hub: reduce::ReduceSemaphores {
                unpacked: sfpu.unpacked,
                consumed: sfpu.free,
                computed: sfpu.computed,
                packed: l1.semaphore("boundary packed"),
            },
            product,
            init: l1.semaphore_init(),
        })
    }
}

/// `b` on the units at `tiles`. `None` where it does not fit it: more than half a tile of rows, streams
/// its parts do not divide, too few units or too little L1.
pub(crate) fn boundary(
    alloc: &mut DramAlloc,
    b: &Boundary<'_>,
    tiles: &[At],
) -> Result<Option<BoundaryWork>> {
    let Some(cut) = Cut::of(b)? else {
        return Ok(None);
    };
    let b_slots = b.how.map(|how| how.route.b_slot());
    // A weight's tile is read whole into its slot.
    let whole = |t: &DramTensor, slot: u32| t.tile(0, 0).len32() == slot;
    let [narrow, wide] = b_slots;
    if !whole(b.down, narrow) || !whole(b.inject, narrow) || !whole(b.up, wide) {
        return Ok(None);
    }
    let Some(crew) = Crew::of(tiles, cut.parts, cut.sums()) else {
        return Ok(None);
    };
    let Some(at) = Slots::plan(&cut, b_slots) else {
        return Ok(None);
    };
    let Some(kernels) = PartKernels::of(&cut, &at, b.how)? else {
        return Ok(None);
    };
    let mut made = |cols| DramTensor::alloc_elem(alloc, b.x.rows, cols, Elem::F32);
    let (x_next, mixed) = (made(b.x.cols)?, made(b.write.y.cols)?);
    let w_next = made(cut.streams)?;
    let of = Op {
        b,
        cut: &cut,
        at: &at,
        crew: &crew,
    };
    let mut jobs: Vec<Job> = Vec::with_capacity(crew.units());
    jobs.extend((0..cut.parts).map(|p| of.part(p, &kernels, [&x_next, &mixed])));
    jobs.extend((0..cut.sums()).map(|hub| of.hub(hub, &w_next)));
    jobs.push(of.root());
    if !jobs.iter().all(one_list) {
        return Ok(None);
    }
    let Residual { y, w } = b.write;
    let reads = [b.x, y, w, b.scale.0, b.down, b.up, b.inject];
    let desc = crate::graph::OpDesc::new("hyper_boundary", reads, [&x_next, &mixed, &w_next]);
    Ok(Some(BoundaryWork {
        x_next,
        mixed,
        w_next,
        jobs,
        desc,
    }))
}

/// The kernels every part runs, in their order.
struct PartKernels {
    write: Step,
    normalise: Step,
    narrow: Step,
    widen: Step,
    mix: Step,
}

impl PartKernels {
    /// `None` where a product's programs are too long to keep on a tile.
    fn of(cut: &Cut, at: &Slots, [down, up]: [Arithmetic; 2]) -> Result<Option<Self>> {
        let span = Span {
            streams: cut.streams,
            cols: cut.cols,
            rows: cut.rows,
            sems: at.sfpu,
        };
        let sums = |round: &Range<usize>| slot(at.sums.sums, round.start);
        let own = |round: &Range<usize>| slot(at.own, round.start);
        let [first, second] = cut.rounds();
        let block = |how: Arithmetic, [kt, cols]: [usize; 2], [a_at, b_at, out_at]: [u32; 3]| {
            ResidentBlock {
                kt,
                cols,
                a_at,
                b_at,
                out_at,
                route: how.route,
                fidelity: how.fidelity,
                b_by_column: true,
                pack: PackLayout::Tiles,
                sems: at.product,
            }
        };
        let (tiles, low) = (cut.tiles(), cut.low);
        // The next weights' column is one more of `down`'s.
        let narrow = block(down, [tiles, low + 1], [at.xn, at.down, own(&second)]);
        let widen = block(up, [low, tiles], [sums(&second), at.up, at.logits]);
        if !narrow.admitted() || !widen.admitted() {
            return Ok(None);
        }
        // One chunk at a time: what the next reads and computes on is the last one's result.
        let step = |programs| Step::kernel(programs, at.init.clone(), None);
        let product = |block: ResidentBlock| {
            let (programs, mop) = block.kernel();
            Step::Kernel {
                programs,
                init: at.init.clone(),
                mop: Box::new(mop),
                half: None,
            }
        };
        Ok(Some(PartKernels {
            write: step(
                Write {
                    of: span,
                    x: at.x,
                    y: at.y,
                    w: at.w,
                    squares: own(&first),
                }
                .programs()?,
            ),
            normalise: step(
                Normalise {
                    of: span,
                    x: at.x,
                    scale: at.scale,
                    inverses: sums(&first),
                    out: at.xn,
                }
                .programs()?,
            ),
            narrow: product(narrow),
            widen: product(widen),
            mix: step(
                Mix {
                    of: span,
                    logits: at.logits,
                    xn: at.xn,
                    out: at.mixed,
                }
                .programs()?,
            ),
        }))
    }
}

const NAMES: ListNames = ListNames {
    reads: "boundary gather",
    writes: "boundary scatter",
};

/// The op as its units' jobs are made from it.
struct Op<'a> {
    b: &'a Boundary<'a>,
    cut: &'a Cut,
    at: &'a Slots,
    crew: &'a Crew<'a>,
}

impl Op<'_> {
    /// Part `p`. Its weights and scale are read while the first round's sums are made.
    fn part(&self, p: usize, kernels: &PartKernels, [x_next, mixed]: [&DramTensor; 2]) -> Job {
        let (cut, at, crew) = (self.cut, self.at, self.crew);
        let Residual { y, w } = self.b.write;
        let own = p * cut.cols..(p + 1) * cut.cols;
        let [first, second] = cut.rounds();
        // Every stream's tiles of this part, a run each.
        let streams = |base: u32| {
            let run = move |(s, run): (usize, Range<usize>)| (slot(base, s * cut.cols), run);
            cut.columns(p).enumerate().map(run)
        };
        let run =
            |t: &DramTensor, run: Range<usize>, to| read_run(&t.tensor_ref(), run, t.grid()[1], to);
        let mut job = Job::new();
        let mut chunk = |reads: Vec<Entry>, kernel: &Step, writes: Vec<Entry>| {
            let kernel = std::iter::once(kernel.clone());
            crate::job::push_block(&mut job, NAMES, reads, kernel, writes);
        };

        let mut reads: Vec<Entry> = streams(at.x)
            .flat_map(|(to, of)| run(self.b.x, of, to))
            .collect();
        reads.extend(run(y, own.clone(), at.y));
        reads.extend(run(w, 0..1, at.w));
        let mut writes = crew.send(p, &first, slot(at.own, first.start), &at.sums);
        writes
            .extend(streams(at.x).flat_map(|(from, of)| write_run(from, &x_next.tensor_ref(), of)));
        chunk(reads, &kernels.write, writes);

        let mut reads: Vec<Entry> = streams(at.scale)
            .flat_map(|(to, of)| run(self.b.scale.0, of, to))
            .collect();
        reads.extend(self.weights(p));
        reads.push(Crew::ready(0));
        chunk(reads, &kernels.normalise, Vec::new());

        // The next weights' part lies behind the round's.
        let sent = second.start..second.end + 1;
        let writes = crew.send(p, &sent, slot(at.own, sent.start), &at.sums);
        chunk(Vec::new(), &kernels.narrow, writes);
        chunk(vec![Crew::ready(1)], &kernels.widen, Vec::new());

        let mut writes = write_run(at.mixed, &mixed.tensor_ref(), own).to_vec();
        writes.extend(crew.part_done(p, 2));
        chunk(Vec::new(), &kernels.mix, writes);
        job
    }

    /// Part `p`'s tiles of `down`, `inject` and `up`, each column's one after another.
    fn weights(&self, p: usize) -> Vec<Entry> {
        let (cut, at, b) = (self.cut, self.at, self.b);
        let [narrow, wide] = b.how.map(|how| how.route.b_slot());
        let rows = || cut.columns(p).flatten();
        let low = (0..cut.low).map(|j| (b.down, j)).chain([(b.inject, 0)]);
        let narrow_tiles = low.flat_map(|(t, j)| rows().map(move |k| t.tile(k, j)));
        let wide_tiles = rows().flat_map(|j| (0..cut.low).map(move |k| b.up.tile(k, j)));
        let mut entries = read_tiles(narrow_tiles, at.down, narrow);
        entries.extend(read_tiles(wide_tiles, at.up, wide));
        entries
    }

    /// The unit that makes sum `hub`.
    fn hub(&self, hub: usize, w_next: &DramTensor) -> Job {
        let (cut, at, crew) = (self.cut, self.at, self.crew);
        let mut reads = Crew::starts().to_vec();
        reads.push(crew.arrived());
        let mut writes = crew.hub_open().to_vec();
        let layout = reduce::Layout {
            outputs: 1,
            per: cut.parts.div_ceil(2),
            in_at: at.sums.arrived,
            out_at: at.sums.made,
            sems: at.hub,
            init: at.init.clone(),
        };
        let [first, second] = cut.rounds();
        let programs = if first.contains(&hub) {
            let of = tensor::StatisticOf::InverseOfHalves {
                parts: cut.parts,
                cols: 32 * cut.wide,
                eps: self.b.scale.1.into(),
            };
            tensor::statistic_programs(of, layout.per, cut.rows, &layout)
        } else {
            let parts = cut.parts - usize::from(DROP_PART.on());
            let layout = reduce::Layout {
                per: parts.div_ceil(2),
                ..layout
            };
            let squash = match second.contains(&hub) {
                true => Squash::Silu,
                false => Squash::TwiceSigmoid,
            };
            squash.programs([parts, cut.streams], cut.rows, &layout)
        };
        if first.contains(&hub) || second.contains(&hub) {
            writes.extend(crew.hand_in(hub, &at.sums));
        } else {
            writes.extend(write_run(at.sums.made, &w_next.tensor_ref(), 0..1));
            writes.push(crew.hub_done(hub));
        }
        let mut job = Job::new();
        push_chunk(&mut job, NAMES, reads, (programs, &at.init), writes);
        job
    }

    /// The unit that hands the sums out.
    fn root(&self) -> Job {
        let (cut, at, crew) = (self.cut, self.at, self.crew);
        let rounds = cut.rounds();
        let mut writes = crew.root_open();
        for round in &rounds {
            writes.extend(crew.hand_out(round, &at.sums));
        }
        writes.extend(crew.root_done(rounds[1].end, rounds.len() as u32));
        // A kernel whose result nobody reads: every chunk has one.
        let layout = reduce::Layout {
            outputs: 1,
            per: 1,
            in_at: at.sums.arrived,
            out_at: at.sums.made,
            sems: at.hub,
            init: at.init.clone(),
        };
        let idle = crate::hub_sums::copy_programs(1, &layout);
        let mut job = Job::new();
        let reads = Crew::starts().to_vec();
        push_chunk(&mut job, NAMES, reads, (idle, &at.init), writes);
        job
    }
}

/// `tiles` read to slots of `bytes` one after another from `to`, those that lie one after another in a
/// channel too in one request as long as the NoC takes it.
fn read_tiles(
    tiles: impl Iterator<Item = tt_isa::dram::DramRange>,
    to: u32,
    bytes: u32,
) -> Vec<Entry> {
    let mut runs: Vec<(tt_isa::dram::DramRange, u32)> = Vec::new();
    for tile in tiles {
        match runs.last_mut() {
            Some((first, n))
                if first.channel() == tile.channel()
                    && first.offset32() + *n * bytes == tile.offset32()
                    && (*n + 1) * bytes <= MAX_REQUEST_BYTES =>
            {
                *n += 1;
            }
            _ => runs.push((tile, 1)),
        }
    }
    let mut at = to;
    let read = |(turn, (first, n)): (usize, (tt_isa::dram::DramRange, u32))| {
        let entry = read_bytes(first, 0..n * bytes, turn, at);
        at += n * bytes;
        entry
    };
    runs.into_iter().enumerate().map(read).collect()
}
