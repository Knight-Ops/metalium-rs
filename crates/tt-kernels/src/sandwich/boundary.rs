//! The whole boundary as one op, its units linked by credits.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use tt_isa::dataflow::Action;
use tt_isa::dm::{self, record, TILE_SLOT};

use super::programs::{HALF_BYTES, HALF_ROWS};
use super::{error, part_reads, part_tiles, parts_input, pass_programs, takes, Entries, Pass};
use crate::between_units::{copy_from, copy_to, multicast_in_run, At, CreditSlot, Rect};
use crate::code::Programs;
use crate::job::{push_chunk, slot, Entry, ListNames};
use crate::l1::{Placed, Requirements};
use crate::runtime::SemaphoreInit;
use crate::sfpu::kernel::{self as sk, Formats, Input, Out};
use crate::sfpu::reduce;
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Result, Step, Work};
use crate::tile_op::multicast::transfer;

/// Tile rows a unit's parts of a linked op take, at most: one of [`ready_word`]'s credit words each.
pub(super) const ROWS_A_UNIT: usize = 4;

/// The credit word tile row `i` of a unit's counts its inverses in.
pub(super) fn ready_word(i: usize) -> CreditSlot {
    use crate::tile_op::reuse::{FREED, READY, READY_B};
    CreditSlot::new([READY, FREED[0], FREED[1], READY_B][i])
}

/// Hubs a norm has where the sums are sent to them: each half of a tile's rows ([`HALF_ROWS`]) its
/// own.
pub(super) const HALVES: usize = 2;

/// The credit word a unit of one row learns in that the first norm's hub of `half` has started the
/// op, and the one it counts that half's inverses in: [`ready_word`]s of rows it has not.
pub(super) fn half_words(half: usize) -> [CreditSlot; 2] {
    [ready_word(2 * half + 1), ready_word(2 * half)]
}

/// The credit words a row's hub counts its parts' sums of squares in, the first norm's and the
/// second's.
pub(super) fn squares_word(norm: usize) -> CreditSlot {
    CreditSlot::new(crate::tile_op::reuse::FREED_B[norm])
}

/// The tile rows each group of `parts` units takes, where `units` make a group at least: as many
/// groups as they make, their rows even. Unit `g parts + p` runs part `p` of group `g`'s rows.
pub(super) fn deal(rows: usize, parts: usize, units: usize) -> Option<Vec<Range<usize>>> {
    let groups = (units / parts.max(1)).min(rows);
    if parts < 2 || groups == 0 {
        return None;
    }
    let (each, over) = (rows / groups, rows % groups);
    let most = rows.div_ceil(groups);
    (most <= ROWS_A_UNIT.min(parts)).then(|| {
        let at = |g: usize| g * each + g.min(over);
        (0..groups).map(|g| at(g)..at(g + 1)).collect()
    })
}

/// The stream's sum and norms as one op ([`linked`]) to run on `units` units: its first result with
/// its jobs, and its second.
pub(crate) struct Linked {
    pub work: Work,
    pub normed: Option<DramTensor>,
    pub units: usize,
}

/// What [`linked`] reads: the parts, the first norm's scale and epsilon, the stream, and the second
/// norm's scale, epsilon and result.
pub(crate) struct Stream<'a> {
    pub parts: [&'a DramTensor; 2],
    pub scale: (&'a DramTensor, f32),
    pub x: &'a DramTensor,
    pub then: Option<(&'a DramTensor, f32, Elem)>,
    /// Where a BF16 second result of a few rows is written again stacked (`tensor::stack_rows`).
    pub stack: Option<&'a DramTensor>,
}

/// `y = x + norm(a + b) g`, and `n = norm(y) h`, as one op whose units hand each other the sums of
/// squares and the inverses: the five passes' programs over the same parts, so their bits, with what
/// stays on a unit left in its L1. `None` where a row's parts outnumber the units of `tiles`, a unit
/// would take more rows than [`ROWS_A_UNIT`], or L1 or a unit's list has no room: the passes, an op
/// each, run then.
///
/// A unit runs part `p` of each tile row `i` of its group: every row's sum, then every row's `y`,
/// then every row's `n`. A row's **hub** for a norm is one of the group's units, another each row
/// and norm:
///
/// - A part's sum of squares is packed past its tiles; RISCV NC credits the hub's
///   [`squares_word`]. The hub, once it has counted every part, copies their sums
///   ([`copy_from`]), and makes the inverse. A part does not finish before that inverse reaches
///   it, so its sum is there until it is read.
/// - The hub's NC multicasts the inverse to the slot before each part's next operand, then raises
///   the row's [`ready_word`] on each: to 1 for the first norm's and 2 for the second's. Every
///   unit it writes to has started the op and is done with that slot, having sent the sum the
///   inverse is of.
///
/// **Where every group has one row** (a step's, up to two tile rows of a wide stream), a norm has two
/// hubs, one for each half of the tile's rows ([`half_words`]). A part sends each its half of the sum
/// of squares, two parts' halves a tile there, once the hub has told that it has started the op; the
/// hub makes half the inverse in a slot of its own and multicasts that. What a hub adds up is then
/// half as many tiles of half as many rows, in the same order, so the same bits.
///
/// A sum waits for nothing, a row's inverse for its sums, and its next pass for that inverse, in the
/// order each unit runs them, so the waits cannot cycle. Each unit leaves its words at zero.
pub(crate) fn linked(
    alloc: &mut DramAlloc,
    stream: &Stream<'_>,
    tiles: &[At],
) -> Result<Option<Linked>> {
    let input = stream.check()?;
    let (rows, cols) = (stream.x.rows, stream.x.cols);
    let norms = 1 + usize::from(stream.then.is_some());
    let Some(cut) = Cut::of([rows, cols], norms, tiles) else {
        return Ok(None);
    };
    let Some(strips) = Strips::plan(&cut) else {
        return Ok(None);
    };
    let mut kernels = Kernels::new(&cut, &strips, stream, input);
    let normed_elem = match kernels.formats(Which::Scale)?.out {
        Out::Bf16Unrounded => Elem::BF16,
        _ => Elem::F32,
    };
    let y = DramTensor::alloc_elem(alloc, rows, cols, Elem::F32)?;
    let normed = match stream.then {
        Some(_) => Some(DramTensor::alloc_elem(alloc, rows, cols, normed_elem)?),
        None => None,
    };
    let mut jobs = Vec::with_capacity(cut.groups.len() * cut.parts);
    for group in 0..cut.groups.len() {
        for p in 0..cut.parts {
            let unit = Unit {
                cut: &cut,
                strips: &strips,
                stream,
                y: &y,
                normed: normed.as_ref(),
                group,
                p,
                job: Job::new(),
            };
            jobs.push(unit.job(&mut kernels)?);
        }
    }
    if !jobs.iter().all(one_list) {
        return Ok(None);
    }
    let Stream { parts, x, .. } = *stream;
    let reads = parts.into_iter().chain([x]).chain(stream.scales());
    let writes = std::iter::once(&y).chain(&normed).chain(stream.stack);
    let desc = crate::graph::OpDesc::new("stream sum norms", reads, writes);
    let units = jobs.len();
    LINKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Some(Linked {
        work: Work { out: y, jobs, desc },
        normed,
        units,
    }))
}

impl<'a> Stream<'a> {
    fn scales(&self) -> impl Iterator<Item = &'a DramTensor> {
        std::iter::once(self.scale.0).chain(self.then.map(|t| t.0))
    }

    /// How the parts are read. Refused where a tensor is not of the stream's shape and format.
    fn check(&self) -> Result<Input> {
        let ([a, b], x) = (self.parts, self.x);
        let (rows, cols) = (x.rows, x.cols);
        let shape = |t: &DramTensor| [t.rows, t.cols];
        let sound = takes(cols)
            && rows > 0
            && [a, b].iter().all(|t| shape(t) == [rows, cols])
            && self.scales().all(|g| shape(g) == [32, cols]);
        if !sound {
            return Err(error(format!(
                "[{rows}, {cols}] with parts {:?} and scales {:?}",
                [a, b].map(shape),
                self.scales().map(shape).collect::<Vec<_>>()
            )));
        }
        let input = parts_input(a.elem)?;
        b.expect("a stream's part", a.elem)?;
        for t in self.scales().chain([x]) {
            t.expect("a stream", Elem::F32)?;
        }
        Ok(input)
    }
}

/// The stream dealt to units: a group of `parts` units a few tile rows, each a part of their columns.
struct Cut<'a> {
    rows: usize,
    cols: usize,
    /// The stream's tile columns, and the most of them a part has.
    ct: usize,
    widest: usize,
    parts: usize,
    /// Each group's tile rows, and the most of them.
    groups: Vec<Range<usize>>,
    most: usize,
    norms: usize,
    /// Whether the parts send their sums of squares to a norm's two hubs, a half each: every group then
    /// has one row.
    sent: bool,
    tiles: &'a [At],
}

impl<'a> Cut<'a> {
    fn of([rows, cols]: [usize; 2], norms: usize, tiles: &'a [At]) -> Option<Self> {
        let (rt, ct, widest) = (rows.div_ceil(32), cols / 32, part_tiles(rows, cols));
        let parts = ct.div_ceil(widest);
        let groups = deal(rt, parts, tiles.len())?;
        let most = groups.iter().map(|g| g.len()).max().unwrap_or(0);
        Some(Cut {
            rows,
            cols,
            ct,
            widest,
            parts,
            groups,
            most,
            norms,
            sent: most == 1 && parts >= HALVES * norms,
            tiles,
        })
    }

    /// The part that is the hub of a group's row `i` for a norm: one unit twice only where the rows'
    /// hubs outnumber the units, their two norms' sums then in slots of their own. A row alone in its
    /// group has two hubs as well: with both on one unit, its slots reached into where the product
    /// after it reads its weights ahead (Muse Glimmer's step, card 0, `1798053059`: `gate|up` 351 us,
    /// its units under this op reading nothing ahead).
    fn hub(&self, norm: usize, i: usize) -> usize {
        (norm * self.most + i) % self.parts
    }

    /// The part that is the hub of a `half` for a norm, where the sums are sent.
    fn half_hub(&self, norm: usize, half: usize) -> usize {
        HALVES * norm + half
    }

    /// The norms whose sums a hub holds at once.
    fn hub_strips(&self) -> usize {
        if self.norms * self.most > self.parts {
            self.norms
        } else {
            1
        }
    }

    /// The slots of a hub's sums: two parts' halves a tile where they are sent.
    fn gathered(&self) -> usize {
        if self.sent {
            self.parts.div_ceil(2)
        } else {
            self.parts
        }
    }

    /// Tiles of part `p`.
    fn long(&self, p: usize) -> usize {
        self.widest.min(self.ct - p * self.widest)
    }
}

/// Where a unit's tiles lie in its L1: a run of `n` tiles of row `i` has two strips of `n + 2` slots.
/// The first ([`Self::sums`]) is the inverse, `a` and then `s` in its place, and the sum of squares; then
/// `n`. The second ([`Self::results`]) the inverse, `x` and then `y`, and its sum of squares.
struct Strips {
    l1: Placed,
    /// The slots of a strip.
    strip: usize,
    /// Whether the first row's second part has a strip of its own.
    apart: bool,
    /// The slots between two norms' sums of squares at a hub.
    norm_squares: usize,
}

impl Strips {
    /// `None` where L1 has no room for them.
    fn plan(cut: &Cut<'_>) -> Option<Self> {
        let strip = cut.widest + 2;
        let mut req = Requirements::new(1);
        let mut scratch = |name, slots: usize| {
            let bytes = slots as u64 * TILE_SLOT;
            req.scratch(name, bytes, tt_isa::dram::ALIGN, 0..1);
        };
        scratch("stream sums", cut.most * strip);
        scratch("stream results", cut.most * strip);
        scratch("stream scale", strip);
        if cut.norms > 1 {
            scratch("stream next scale", strip);
        }
        // The second part waits where the row's stream comes later. A unit reads its first row's stream
        // once its last but one sum is done (two chunks deep): a unit of one row reads it under that
        // row's sum, so where any unit has one row, the first's second part is apart.
        let apart = cut.groups.iter().any(|g| g.len() == 1);
        if apart {
            scratch("stream second part", strip);
        }
        scratch("stream squares", cut.hub_strips() * cut.gathered());
        if cut.sent {
            scratch("stream inverse", 1);
        }
        req.semaphore("stream unpacked", 0, 0..1);
        req.semaphore("stream free", 1, 0..1);
        req.semaphore("stream computed", 0, 0..1);
        req.semaphore("stream packed", 1, 0..1);
        let req = Arc::new(req);
        let plan = req.plan(crate::l1::arena()).ok()?;
        Some(Strips {
            l1: Placed::new(req, plan, 0),
            strip,
            apart,
            norm_squares: if cut.hub_strips() > 1 {
                cut.gathered()
            } else {
                0
            },
        })
    }

    fn sems(&self) -> sk::SfpuSemaphores {
        sk::SfpuSemaphores {
            unpacked: self.l1.semaphore("stream unpacked"),
            computed: self.l1.semaphore("stream computed"),
            free: self.l1.semaphore("stream free"),
        }
    }

    fn sums(&self, i: usize) -> u64 {
        slot(self.l1.addr("stream sums"), i * self.strip)
    }

    fn results(&self, i: usize) -> u64 {
        slot(self.l1.addr("stream results"), i * self.strip)
    }

    /// Where row `i`'s second part is read to.
    fn second(&self, i: usize) -> u64 {
        match i {
            0 if self.apart => self.l1.addr("stream second part"),
            _ => self.results(i),
        }
    }

    /// The strip whose tiles are a norm's: the inverse of row `i` before them, their squares after.
    fn of_norm(&self, norm: usize, i: usize) -> u64 {
        [self.sums(i), self.results(i)][norm]
    }

    /// Where a hub gathers a norm's sums of squares.
    fn squares(&self, norm: usize) -> u64 {
        slot(self.l1.addr("stream squares"), norm * self.norm_squares)
    }

    fn scale(&self) -> u64 {
        self.l1.addr("stream scale")
    }

    fn next_scale(&self) -> u64 {
        self.l1.addr("stream next scale")
    }

    /// Where a hub of a half makes its inverse.
    fn inverse(&self) -> u64 {
        self.l1.addr("stream inverse")
    }
}

/// One of a unit's passes over a row.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Which {
    /// The two parts' sum, and its squares'.
    Sum,
    /// `y`, and its squares' sum where a second norm follows.
    Add,
    /// The second norm's `n`.
    Scale,
}

/// The op's programs, each made once: one a pass, a row of a unit's, a length of run and rows held.
struct Kernels<'a> {
    cut: &'a Cut<'a>,
    strips: &'a Strips,
    input: Input,
    /// Each norm's epsilon.
    eps: [f32; 2],
    /// The second norm's result, where there is one.
    out: Option<Elem>,
    init: Vec<SemaphoreInit>,
    passes: BTreeMap<(Which, usize, usize, u32), Programs>,
    inverses: BTreeMap<(usize, usize, u32), Programs>,
}

impl<'a> Kernels<'a> {
    fn new(cut: &'a Cut<'a>, strips: &'a Strips, stream: &Stream<'_>, input: Input) -> Self {
        let eps = stream.scale.1;
        Kernels {
            cut,
            strips,
            input,
            eps: [eps, stream.then.map_or(eps, |t| t.1)],
            out: stream.then.map(|t| t.2),
            init: strips.l1.semaphore_init(),
            passes: BTreeMap::new(),
            inverses: BTreeMap::new(),
        }
    }

    fn pass_of(&self, which: Which) -> Pass {
        match which {
            Which::Sum => Pass::Sum,
            Which::Add => Pass::Add {
                squares: self.out.is_some(),
            },
            Which::Scale => Pass::Scale {
                bf16: self.out == Some(Elem::BF16),
            },
        }
    }

    fn formats(&self, which: Which) -> Result<Formats> {
        let input = match which {
            Which::Sum => self.input,
            _ => Input::Fp32,
        };
        let out = match (which, self.out) {
            (Which::Scale, Some(Elem::BF16)) => match tensor::bf16_result() {
                Out::Bf16 | Out::Bf16Unrounded => Out::Bf16Unrounded,
                as_fp32 => as_fp32,
            },
            (Which::Scale, Some(e)) if e != Elem::F32 => {
                return Err(error("a result neither F32 nor BF16"))
            }
            _ => Out::Fp32,
        };
        Ok(Formats { input, out })
    }

    /// `which` over the `n` tiles a unit has of row `i`, `live` tensor rows.
    fn pass(&mut self, which: Which, i: usize, n: usize, live: u32) -> Result<Programs> {
        if let Some(made) = self.passes.get(&(which, i, n, live)) {
            return Ok(made.clone());
        }
        let at = self.strips;
        let (sums, results) = (at.sums(i), at.results(i));
        let (a_at, b_at, c_at, out_at) = match which {
            Which::Sum => (slot(sums, 1), slot(at.second(i), 1), None, slot(sums, 1)),
            Which::Add => (sums, at.scale(), Some(results), results),
            Which::Scale => (results, at.next_scale(), None, sums),
        };
        let pass = self.pass_of(which);
        let [head, tail] = pass.ends().map(usize::from);
        let layout = sk::Layout {
            tiles: head + n + tail,
            a_at,
            b_at: Some(b_at),
            b_once: false,
            b_per: None,
            c_at,
            out_at,
            sems: at.sems(),
            init: self.init.clone(),
        };
        let made = pass_programs(pass, n, live, &layout, self.formats(which)?)
            .ok_or_else(|| error(format!("a pass over {n} tiles has no program")))?;
        self.passes.insert((which, i, n, live), made.clone());
        Ok(made)
    }

    /// Row `i`'s inverse for a norm, of `live` tensor rows.
    fn inverse(&mut self, norm: usize, i: usize, live: u32) -> Programs {
        let (cut, at, init) = (self.cut, self.strips, &self.init);
        let eps = self.eps[norm].into();
        let make = || {
            let sems = at.sems();
            let layout = reduce::Layout {
                outputs: 1,
                per: cut.gathered(),
                in_at: at.squares(norm),
                out_at: match cut.sent {
                    true => at.inverse(),
                    false => at.of_norm(norm, i),
                },
                sems: reduce::ReduceSemaphores {
                    unpacked: sems.unpacked,
                    consumed: sems.free,
                    computed: sems.computed,
                    packed: at.l1.semaphore("stream packed"),
                },
                init: init.clone(),
            };
            let (parts, cols) = (cut.parts, cut.cols);
            let of = match cut.sent {
                true => tensor::StatisticOf::InverseOfHalves { parts, cols, eps },
                false => tensor::StatisticOf::InverseOfParts { cols, eps },
            };
            tensor::statistic_programs(of, cut.gathered(), live, &layout)
        };
        let made = self.inverses.entry((norm, i, live)).or_insert_with(make);
        made.clone()
    }
}

/// The unit that runs part `p` of a group's rows, and its job as it is made.
struct Unit<'a> {
    cut: &'a Cut<'a>,
    strips: &'a Strips,
    stream: &'a Stream<'a>,
    y: &'a DramTensor,
    normed: Option<&'a DramTensor>,
    group: usize,
    p: usize,
    job: Job,
}

/// `n` tiles of `t` from tile `at`, read to consecutive slots from `to`.
fn read_run(t: &DramTensor, at: usize, n: usize, to: u64) -> [Entry; 3] {
    let r = t.tensor_ref().encode();
    let ct = t.grid()[1] as u32;
    let head = [
        record::READ_RUN,
        at as u32,
        n as u32,
        to as u32,
        0,
        ct,
        0,
        0,
    ];
    [head, r[0], r[1]]
}

/// `n` consecutive slots from `from` written to the tiles of `t` from tile `at`.
fn write_run(t: &DramTensor, at: usize, n: usize, from: u64) -> [Entry; 3] {
    let r = t.tensor_ref().encode();
    let head = [
        record::WRITE_RUN,
        at as u32,
        n as u32,
        from as u32,
        0,
        0,
        0,
        0,
    ];
    [head, r[0], r[1]]
}

impl Unit<'_> {
    /// Every row's sum, then every row's `y`, then every row's `n`, each norm's inverses made before the
    /// pass that takes them.
    fn job(mut self, kernels: &mut Kernels<'_>) -> Result<Job> {
        let (at, n, first) = (self.strips, self.tiles(), self.first());
        self.sums(kernels)?;
        // The first row's stream and the scale, read before this unit waits for anything.
        let mut ahead = Entries::new();
        ahead.extend(read_run(
            self.stream.x,
            self.at(0),
            n,
            slot(at.results(0), 1),
        ));
        ahead.extend(read_run(self.stream.scale.0, first, n, slot(at.scale(), 1)));
        let ahead = self.inverses(0, ahead, kernels);
        self.scaled_sums(ahead, kernels)?;
        if let (Some((scale, ..)), Some(normed)) = (self.stream.then, self.normed) {
            let ahead = read_run(scale, first, n, slot(at.next_scale(), 1)).to_vec();
            let ahead = self.inverses(1, ahead, kernels);
            self.normed(normed, ahead, kernels)?;
        }
        let words = self.words_back_to_zero();
        let Some(Step::List { entries, .. }) = self.job.last_mut() else {
            unreachable!("a chunk ends with its writes")
        };
        entries.extend(words);
        Ok(self.job)
    }

    fn chunk(
        &mut self,
        reads: Entries,
        programs: Programs,
        kernels: &Kernels<'_>,
        writes: Entries,
    ) {
        let names = ListNames {
            reads: "stream gather",
            writes: "stream scatter",
        };
        push_chunk(
            &mut self.job,
            names,
            reads,
            (programs, &kernels.init),
            writes,
        );
    }

    /// Its group's tile rows.
    fn rows(&self) -> Range<usize> {
        self.cut.groups[self.group].clone()
    }

    /// The tile of the group's unit of part `p`.
    fn tile(&self, p: usize) -> At {
        self.cut.tiles[self.group * self.cut.parts + p]
    }

    fn me(&self) -> At {
        self.tile(self.p)
    }

    /// The group's other units, as rectangles.
    fn others(&self) -> Vec<Rect> {
        let others = (0..self.cut.parts).filter(|&q| q != self.p);
        let tiles: Vec<At> = others.map(|q| self.tile(q)).collect();
        crate::residency::rectangles(&tiles)
    }

    /// The tiles of its part, and the first one's column.
    fn tiles(&self) -> usize {
        self.cut.long(self.p)
    }

    fn first(&self) -> usize {
        self.p * self.cut.widest
    }

    /// The first tile of its part of the group's row `i`.
    fn at(&self, i: usize) -> usize {
        (self.rows().start + i) * self.cut.ct + self.first()
    }

    /// The tensor rows of the group's row `i`.
    fn live(&self, i: usize) -> u32 {
        (self.cut.rows - 32 * (self.rows().start + i)).min(32) as u32
    }

    /// The tensor rows of each half of the group's one row of tiles, a hub each; none where the sums are
    /// not sent.
    fn halves(&self) -> Vec<u32> {
        if !self.cut.sent {
            return Vec::new();
        }
        let live = self.live(0);
        let half = |at: u32| (live - at).min(HALF_ROWS);
        (0..live).step_by(HALF_ROWS as usize).map(half).collect()
    }

    /// Whether it is the hub of `half` for a norm.
    fn has_half(&self, norm: usize, half: usize) -> bool {
        self.cut.half_hub(norm, half) == self.p
    }

    /// Every row's sum of the two parts, its squares' sum sent to that row's hub.
    fn sums(&mut self, kernels: &mut Kernels<'_>) -> Result<()> {
        let (at, n) = (self.strips, self.tiles());
        let [a, b] = self.stream.parts;
        let opens = (0..self.halves().len()).find(|&half| self.has_half(0, half));
        for i in 0..self.rows().len() {
            let mut reads = part_reads(a, self.at(i), n, slot(at.sums(i), 1));
            reads.extend(part_reads(b, self.at(i), n, slot(at.second(i), 1)));
            let mut writes = self.send_squares(0, i);
            if let Some(half) = opens {
                // The group told that this unit's slots are the op's, ahead of the
                // chunk's results (`multicast::writer_list`).
                reads.splice(0..0, [Action::Reserve, Action::Push].map(transfer));
                let [word, _] = half_words(half);
                let mut open = vec![transfer(Action::Wait), word.add(self.me(), 1)];
                open.extend(self.others().into_iter().map(|rect| word.show(rect)));
                open.push(transfer(Action::Pop));
                writes.splice(0..0, open);
            }
            let programs = kernels.pass(Which::Sum, i, n, self.live(i))?;
            self.chunk(reads, programs, kernels, writes);
        }
        Ok(())
    }

    /// Every row's `y`, from the scale and the stream: `ahead` is the first's reads.
    fn scaled_sums(&mut self, mut ahead: Entries, kernels: &mut Kernels<'_>) -> Result<()> {
        let (at, n) = (self.strips, self.tiles());
        for i in 0..self.rows().len() {
            let mut reads = std::mem::take(&mut ahead);
            if i > 0 {
                let x = read_run(self.stream.x, self.at(i), n, slot(at.results(i), 1));
                reads.extend(x);
            }
            reads.extend(self.inverses_ready(i, 1));
            let mut writes = Entries::new();
            if self.normed.is_some() {
                writes = self.send_squares(1, i);
            }
            writes.extend(write_run(self.y, self.at(i), n, slot(at.results(i), 1)));
            let programs = kernels.pass(Which::Add, i, n, self.live(i))?;
            self.chunk(reads, programs, kernels, writes);
        }
        Ok(())
    }

    /// Every row's `n` into `normed`: `ahead` is the first's reads.
    fn normed(
        &mut self,
        normed: &DramTensor,
        mut ahead: Entries,
        kernels: &mut Kernels<'_>,
    ) -> Result<()> {
        let (n, first) = (self.tiles(), self.first());
        for i in 0..self.rows().len() {
            let mut reads = std::mem::take(&mut ahead);
            reads.extend(self.inverses_ready(i, 2));
            let from = slot(self.strips.sums(i), 1);
            let mut writes = write_run(normed, self.at(i), n, from).to_vec();
            if let (Some(stack), Some(height)) =
                (self.stream.stack, tensor::stack_height(self.cut.rows))
            {
                let (tiles, from) = (first..first + n, from + dm::TILE_DATA);
                writes.extend(tensor::stack_writes(stack, height, tiles, from, TILE_SLOT));
            }
            let programs = kernels.pass(Which::Scale, i, n, self.live(i))?;
            self.chunk(reads, programs, kernels, writes);
        }
        Ok(())
    }

    /// Row `i`'s sum of squares to its hub, before a credit of it.
    fn send_squares(&self, norm: usize, i: usize) -> Entries {
        let (cut, at) = (self.cut, self.strips);
        if !cut.sent {
            return vec![squares_word(norm).add(self.tile(cut.hub(norm, i)), 1)];
        }
        let own = slot(at.of_norm(norm, i), 1 + self.tiles()) + dm::TILE_DATA;
        let to = slot(at.squares(norm), self.p / 2) + dm::TILE_DATA;
        let to = to + (self.p % 2) as u64 * HALF_BYTES;
        // Every half's write before the credits, each of which waits for them all.
        let (mut writes, mut credits) = (Vec::new(), Vec::new());
        for half in 0..self.halves().len() {
            let hub = self.tile(cut.half_hub(norm, half));
            if norm == 0 && !self.has_half(norm, half) {
                let [open, _] = half_words(half);
                writes.push(open.wait(1));
            }
            let from = own + half as u64 * HALF_BYTES;
            writes.extend(copy_to(hub, from as u32, to as u32, HALF_BYTES as u32));
            credits.push(squares_word(norm).add(hub, 1));
        }
        writes.extend(credits);
        writes
    }

    /// The inverses for a norm that this unit makes, each sent to the whole group. The first one's list
    /// starts with `ahead`, which is what is left of it where this unit is no hub.
    fn inverses(&mut self, norm: usize, mut ahead: Entries, kernels: &mut Kernels<'_>) -> Entries {
        for (half, live) in self.halves().into_iter().enumerate() {
            if self.has_half(norm, half) {
                let reads = std::mem::take(&mut ahead);
                self.invert_half(norm, half, live, reads, kernels);
            }
        }
        for i in 0..self.rows().len() {
            if !self.cut.sent && self.cut.hub(norm, i) == self.p {
                let reads = std::mem::take(&mut ahead);
                self.invert_row(norm, i, reads, kernels);
            }
        }
        ahead
    }

    /// Half a tile of a norm's inverse, `live` rows, to its place on every unit of the group.
    fn invert_half(
        &mut self,
        norm: usize,
        half: usize,
        live: u32,
        mut reads: Entries,
        kernels: &mut Kernels<'_>,
    ) {
        let at = self.strips;
        reads.push(squares_word(norm).wait(self.cut.parts as u32));
        let from = (at.inverse() + dm::TILE_DATA) as u32;
        let to = at.of_norm(norm, 0) + dm::TILE_DATA + half as u64 * HALF_BYTES;
        let (to, bytes) = (to as u32, HALF_BYTES as u32);
        let [_, ready] = half_words(half);
        let mut writes = self.to_others(from, to, bytes);
        writes.extend(copy_to(self.me(), from, to, bytes));
        writes.extend(self.tell_group(ready));
        let programs = kernels.inverse(norm, 0, live);
        self.chunk(reads, programs, kernels, writes);
    }

    /// Row `i`'s inverse for a norm, in its place here and on every other unit of the group.
    fn invert_row(&mut self, norm: usize, i: usize, mut reads: Entries, kernels: &mut Kernels<'_>) {
        let (cut, at) = (self.cut, self.strips);
        let (inverse, bytes) = (at.of_norm(norm, i), TILE_SLOT as u32);
        reads.push(squares_word(norm).wait(cut.parts as u32));
        for q in 0..cut.parts {
            let from = slot(inverse, 1 + cut.long(q)) as u32;
            let to = slot(at.squares(norm), q) as u32;
            reads.extend(copy_from(self.tile(q), from, to, bytes));
        }
        let mut writes = self.to_others(inverse as u32, inverse as u32, bytes);
        writes.extend(self.tell_group(ready_word(i)));
        let programs = kernels.inverse(norm, i, self.live(i));
        self.chunk(reads, programs, kernels, writes);
    }

    /// An inverse at `from` here to `to` on the group's other units.
    fn to_others(&self, from: u32, to: u32, bytes: u32) -> Entries {
        let to = to + skew();
        let others = self.others().into_iter();
        let one = |rect| multicast_in_run(rect, from, to, bytes);
        others.map(one).collect()
    }

    /// One more in `word` on every unit of the group, after what was sent before it.
    fn tell_group(&self, word: CreditSlot) -> Entries {
        let mut entries = vec![word.add(self.me(), 1)];
        entries.extend(self.others().into_iter().map(|rect| word.show(rect)));
        entries
    }

    /// Waits for row `i`'s first `count` norms' inverses, whole.
    fn inverses_ready(&self, i: usize, count: u32) -> Entries {
        if !self.cut.sent {
            return vec![ready_word(i).wait(count)];
        }
        (0..self.halves().len())
            .map(|half| {
                let [_, ready] = half_words(half);
                ready.wait(count)
            })
            .collect()
    }

    /// Its credit words back to zero, each after its last wait on it.
    fn words_back_to_zero(&self) -> Entries {
        let (cut, me) = (self.cut, self.me());
        let (norms, halves) = (cut.norms as u32, self.halves().len());
        let mut words = Entries::new();
        if cut.sent {
            for half in 0..halves {
                let [open, ready] = half_words(half);
                words.extend([ready.take(me, norms), open.take(me, 1)]);
            }
        } else {
            words.extend((0..self.rows().len()).map(|i| ready_word(i).take(me, norms)));
        }
        for norm in 0..cut.norms {
            let hub = match cut.sent {
                true => (0..halves).any(|half| self.has_half(norm, half)),
                false => (0..self.rows().len()).any(|i| cut.hub(norm, i) == self.p),
            };
            if hub {
                words.push(squares_word(norm).take(me, cut.parts as u32));
            }
        }
        words
    }
}

/// Whether `job` is one list whatever a planned capture makes of it, as jobs of different chunk
/// counts must be (`session::linked_groups`): a run whose tensor is resident an entry a tile.
fn one_list(job: &Job) -> bool {
    let mut most = crate::session::LINKED_LIST + job.len() / 3 * crate::session::LINKED_CHUNK;
    for step in job {
        let Step::List { entries, .. } = step else {
            continue;
        };
        let mut i = 0;
        while let Some(e) = entries.get(i) {
            let len = record::len(e[0]).max(1);
            let moves = if record::is_record(e[0]) { e[2] } else { 1 };
            most += len.max(moves as usize);
            i += len;
        }
    }
    most <= dm::LIST_MAX as usize && job.len() / 3 <= crate::session::GROUP_MAX
}

/// Ops made by [`linked`] in this process: what a gate reads to know which way a stream went.
static LINKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many streams this process has summed and normed as one op.
pub fn linked_ops() -> u64 {
    LINKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gate's negative control: each inverse is sent 16 bytes past where its readers take it.
static MISROUTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether [`linked`]'s inverses land 16 bytes past their slots on every unit but the one that made
/// them (a gate's negative control: the results must then differ). Read as an op is built.
#[doc(hidden)]
pub fn probe_misroute(on: bool) {
    MISROUTE.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn skew() -> u32 {
    16 * u32::from(MISROUTE.load(std::sync::atomic::Ordering::Relaxed))
}
