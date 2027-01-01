//! The grouped norm's jobs, with a hyper-connection's write before it or alone, and the tail dealt
//! over all units.

use std::collections::HashMap;
use std::sync::Arc;

use tt_isa::dm::{words, TILE_SLOT};

use super::norm_kernels::{Inject, Phase0, Phase1};
use super::{pick_pow2_bw, read_run, write_norm_fault, write_tiles, WriteNormFault};
use crate::code::Programs;
use crate::graph::OpDesc;
use crate::job::{push_block, slot, Entry, ListNames};
use crate::l1::{Placed, Requirements};
use crate::probe::{Probe, Switch};
use crate::sfpu::kernel::SfpuSemaphores;
use crate::tensor::{DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError};

/// Tiles of a tail's piece: half a strip, so the pieces of a few deferred jobs deal evenly over
/// all units.
const TAIL_TILES: usize = 4;

/// What a tail is judged by, us (card 0, performance contract, `[1024 | 2048, 8192]` in 4 groups,
/// `step427_hyper_fused::probe_norm_tail_times`, 1798053482): a tile of the job a tail takes off
/// the busiest units, a tail's tile, and a tail's fixed cost.
const JOB_US: f64 = 4.0;
const TAIL_US: f64 = 3.0;
const TAIL_FIXED_US: f64 = 40.0;

/// The strips an extra unit defers ([`tail_strips`]), forced; as chosen where unset.
static TAIL_PROBE: Probe<usize> = Probe::unset();

/// Force how many Phase 1 strips each unit with one job more than the others leaves to the tail
/// ([`tail_strips`]; at most all it has; 0: no tail), or `None` for the choice. The results are the
/// same bits either way: for gates and timing.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_norm_tail(strips: Option<usize>) {
    TAIL_PROBE.set(strips);
}

static TAIL_WRONG_STATISTIC: Switch = Switch::off();

/// A negative control for gates: a tail reads the next tile row's or group's statistic in place of
/// its strip's own. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_norm_tail_wrong_statistic(on: bool) {
    TAIL_WRONG_STATISTIC.set(on);
}

static NORM_TAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many norms this process has built with a tail ([`NormTail`]): what a gate reads to know one
/// was.
pub fn norm_tails() -> u64 {
    NORM_TAILS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The Phase 1 strips that each unit with one job more than the others leaves undone, for a second
/// op over all units ([`stream_norm`]'s tail), where `items` jobs of `ht` tiles in strips of `bw`
/// go to `units` units. 0 where no unit has more than another, or the tail would not pay.
///
/// A job's sum of squares is a left fold in tile order, so its Phase 0 stays on one unit; its
/// Phase 1 is tile by tile. Of `r = items mod units` units with a job more, each keeps its Phase 0s
/// and drops Phase 1 strips until it ends with the others; the `r d` dropped strips are dealt over
/// all of them after a barrier.
pub(crate) fn tail_strips(items: usize, units: usize, ht: usize, bw: usize) -> usize {
    let units = units.max(1);
    let extra = items % units;
    if extra == 0 || ht == 0 {
        return 0;
    }
    let strips = ht.div_ceil(bw);
    let least = items / units;
    let most = (least + 1) * strips;
    if let Some(forced) = TAIL_PROBE.get() {
        return forced.min(most);
    }
    // A quarter more than a job's Phase 1: the best of the strips timed at one and at two jobs a
    // unit. With no whole job a unit, a tail lost to its barrier.
    if least == 0 {
        return 0;
    }
    let d = (strips + strips.div_ceil(4)).min(most);
    let pieces = extra * d * bw.div_ceil(TAIL_TILES);
    let tail = TAIL_FIXED_US + (pieces.div_ceil(units) * bw.min(TAIL_TILES)) as f64 * TAIL_US;
    match tail < ht as f64 * JOB_US {
        true => d,
        false => 0,
    }
}

/// Strip width for rows of `ht` tiles: at most half a job, so that two strips are never one job's
/// only slots ([`stream_norm`]'s double buffering), and what the arena holds.
pub(super) fn strip_width(ht: usize, arena_len: u64) -> Option<usize> {
    let fixed = (ht + 2) as u64 * TILE_SLOT + 512;
    pick_pow2_bw((ht / 2).clamp(1, 8), fixed, 4 * TILE_SLOT, arena_len)
}

/// The deferred Phase 1 strips of a [`NormWork`], an op of its own behind the first: `stats` holds
/// the deferred jobs' statistics (tile `(tile row, group)`), and is the caller's to free once both
/// are queued.
pub struct NormTail {
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
    pub stats: DramTensor,
    /// What the tail plans of L1 (the first op's plan), to note once the first is submitted
    /// (`crate::l1::note_planned`): a capture keeps it an op.
    pub(crate) planned: crate::l1::Planned,
}

/// The work [`stream_norm`] returns.
pub struct NormWork {
    /// `x + w y`, with a residual write.
    pub x_next: Option<DramTensor>,
    pub xn: DramTensor,
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
    pub tail: Option<NormTail>,
}

/// The narrowest group, in tiles, that [`grouped_norm`] takes from
/// [`tensor::row_statistic_apply_grouped`]: several strips of the widest.
///
/// [`tensor::row_statistic_apply_grouped`]: crate::tensor::row_statistic_apply_grouped
const STREAMED_TILES: usize = 16;

/// Whether grouped norms stream; as chosen where unset.
static STREAMED_PROBE: Probe<bool> = Probe::unset();

/// Force [`grouped_norm`] on or off for the grouped norms it can run, or `None` for the choice. The
/// same bits either way: for gates and timing.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_grouped_streamed(on: Option<bool>) {
    STREAMED_PROBE.set(on);
}

/// Whether a grouped RMSNorm whose jobs are whole groups of `ht` tiles runs as [`grouped_norm`].
pub(crate) fn grouped_norm_takes(ht: usize) -> bool {
    let wide = STREAMED_PROBE.get().unwrap_or(ht >= STREAMED_TILES);
    wide && strip_width(ht, crate::l1::arena().len()).is_some()
}

/// A hyper-connection's write: `w_s y` for stream `s`, `y` as wide as a stream and `w` a column a stream.
#[derive(Clone, Copy)]
pub(crate) struct Residual<'a> {
    pub(crate) y: &'a DramTensor,
    pub(crate) w: &'a DramTensor,
}

/// A norm's scale, `[1, cols]`.
#[derive(Clone, Copy)]
pub(crate) struct ScaleRow<'a> {
    whole: &'a DramTensor,
    /// The same row packed 32 tiles' to a tile ([`tensor::pack_row`]), if the session keeps it so.
    ///
    /// [`tensor::pack_row`]: crate::tensor::pack_row
    packed: Option<&'a DramTensor>,
}

/// Where a kernel finds the row of the scale of each tile of a strip ([`Phase1::scale_step`]).
#[derive(Clone, Copy)]
struct ScaleAt {
    first: u32,
    step: u64,
}

impl<'a> ScaleRow<'a> {
    pub(crate) fn new(whole: &'a DramTensor, packed: Option<&'a DramTensor>) -> Self {
        ScaleRow { whole, packed }
    }

    /// The record that brings tiles `first..first + cols` of the scale to the slots from `to`: one tile of its packed
    /// row, where that has their rows one after another (16 to a face), else the tiles whole.
    fn read(&self, first: usize, cols: usize, to: u32) -> (Vec<Entry>, ScaleAt) {
        const FACE_ROW: u32 = 16 * 4;
        let row = (first % 32) as u32;
        match self.packed.filter(|_| first % 16 + cols <= 16) {
            Some(packed) => {
                let face = 2 * (row / 16);
                let at = ScaleAt {
                    first: to + face * 16 * FACE_ROW + row % 16 * FACE_ROW,
                    step: u64::from(FACE_ROW),
                };
                (read_run(packed, first / 32, 1, to), at)
            }
            None => {
                let at = ScaleAt {
                    first: to,
                    step: TILE_SLOT,
                };
                (read_run(self.whole, first, cols, to), at)
            }
        }
    }
}

/// Fused L1-resident `x_next = x + w_s * y`, `xn = norm(x_next) * scale` across all tile rows
/// and streams ([`stream_norm`]).
pub(crate) fn hyper_write_norm(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    write: Residual<'_>,
    scale: ScaleRow<'_>,
    streams: usize,
    eps: f32,
    units: usize,
) -> Result<NormWork> {
    let Residual { y, w } = write;
    x.expect("hyper_write_norm x", Elem::F32)?;
    y.expect("hyper_write_norm y", Elem::F32)?;
    w.expect("hyper_write_norm w", Elem::F32)?;
    scale.whole.expect("hyper_write_norm scale", Elem::F32)?;

    let (t_rows, width) = (x.rows, x.cols);
    if streams == 0
        || streams > 32
        || width == 0
        || width % streams != 0
        || (width / streams) % 32 != 0
        || y.rows != t_rows
        || y.cols != width / streams
        || w.rows != t_rows
        || w.cols != streams
        || [scale.whole.rows, scale.whole.cols] != [1, width]
    {
        return Err(TensorError::Shape(format!(
            "hyper_write_norm shape mismatch: x=[{t_rows},{width}] y=[{},{}] w=[{},{}] scale=[{},{}] S={streams}",
            y.rows, y.cols, w.rows, w.cols, scale.whole.rows, scale.whole.cols
        )));
    }
    let norm = Norm {
        x,
        write: Some(write),
        scale,
        groups: streams,
        eps,
    };
    stream_norm(alloc, norm, units)
}

/// The grouped RMSNorm of `x` (`groups` groups of whole tiles a row) times `scale` (`[1, cols]`):
/// bit for bit [`tensor::row_statistic_apply_grouped`], its strips streamed as
/// [`hyper_write_norm`]'s and its uneven jobs' ends dealt over all units ([`stream_norm`]).
///
/// [`tensor::row_statistic_apply_grouped`]: crate::tensor::row_statistic_apply_grouped
pub(crate) fn grouped_norm(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    scale: ScaleRow<'_>,
    groups: usize,
    eps: f32,
    units: usize,
) -> Result<NormWork> {
    x.expect("a grouped norm's rows", Elem::F32)?;
    scale.whole.expect("a grouped norm's scale", Elem::F32)?;
    if groups == 0
        || x.cols % groups != 0
        || (x.cols / groups) % 32 != 0
        || x.cols == 0
        || [scale.whole.rows, scale.whole.cols] != [1, x.cols]
    {
        return Err(TensorError::Shape(format!(
            "a streamed grouped norm of [{}, {}] in {groups} groups, scale [{}, {}]",
            x.rows, x.cols, scale.whole.rows, scale.whole.cols
        )));
    }
    let norm = Norm {
        x,
        write: None,
        scale,
        groups,
        eps,
    };
    stream_norm(alloc, norm, units)
}

/// What [`stream_norm`] computes: the RMSNorm of `x`, or of `x` and `write`'s sum, in `groups` groups a
/// row, times `scale`.
#[derive(Clone, Copy)]
struct Norm<'a> {
    x: &'a DramTensor,
    write: Option<Residual<'a>>,
    scale: ScaleRow<'a>,
    groups: usize,
    eps: f32,
}

/// `xn = norm(z) * scale` by group, `z` either `x` or, with `write` (`y`, `w`), `x + w_s y`, which
/// it also writes. A job is a (tile row, group) and goes strip by strip: Phase 0 reads a strip
/// (and makes and writes `z`'s), leaves it in L1 and adds its squares to the row's sum in `Dst`,
/// in tile order; its last strip makes the statistic. Phase 1 divides and scales the strips where
/// they lie. The strips are double-buffered: B reads the next while the cores work on one.
///
/// Jobs go `items / units` to a unit, and one more to `items % units` of them. Those leave their
/// last Phase 1 strips ([`tail_strips`]) to the work's `tail`, a second op that reads `z` and the
/// statistics back and deals the strips over every unit. Every tile's arithmetic and every sum's
/// order are the same with a tail or without.
fn stream_norm(alloc: &mut DramAlloc, of: Norm<'_>, units: usize) -> Result<NormWork> {
    let (t_rows, width) = (of.x.rows, of.x.cols);
    let ht = width / of.groups / 32;
    let mt = t_rows.div_ceil(32);
    let at = plan(ht)?;

    let items = mt * of.groups;
    let all = units.max(1);
    let deferred = tail_strips(items, all, ht, at.bw);

    let mut make = |rows: usize, cols: usize| DramTensor::alloc_elem(alloc, rows, cols, Elem::F32);
    let x_next = match of.write {
        Some(_) => Some(make(t_rows, width)?),
        None => None,
    };
    let xn = make(t_rows, width)?;
    let stats = match deferred {
        0 => None,
        _ => Some(make(32 * mt, 32 * of.groups)?),
    };
    debug_assert!(of.scale.whole.grid()[1] >= of.groups * ht);

    let mut strips = Strips {
        of,
        at,
        ht,
        fault: of.write.and_then(|_| write_norm_fault()),
        x_next: x_next.as_ref(),
        xn: &xn,
        stats: stats.as_ref(),
        sums: HashMap::new(),
        scales: HashMap::new(),
    };
    let (jobs, left) = strips.jobs([items, all, deferred])?;
    let tail = match &stats {
        Some(stats) => strips.tail(&left, stats, all)?,
        None => Vec::new(),
    };

    let name = match of.write {
        Some(_) => "hyper_write_norm",
        None => "grouped_norm",
    };
    let desc = OpDesc::new(
        name,
        [of.x]
            .into_iter()
            .chain(of.write.into_iter().flat_map(|r| [r.y, r.w]))
            .chain([of.scale.whole])
            .chain(of.scale.packed),
        x_next.iter().chain([&xn]).chain(&stats),
    );
    let z = x_next.as_ref().unwrap_or(of.x);
    let tail = stats.map(|stats| NormTail {
        jobs: tail,
        desc: OpDesc::new(
            "norm_tail",
            [z, &stats, of.scale.whole]
                .into_iter()
                .chain(of.scale.packed),
            [&xn],
        ),
        stats,
        planned: crate::l1::planned(),
    });
    Ok(NormWork {
        x_next,
        xn,
        jobs,
        desc,
        tail,
    })
}

/// Where a job's tiles lie in L1, in strips of `bw` tiles.
struct Slots {
    bw: usize,
    /// The strips of a job.
    strips: usize,
    /// The strips in flight, on alternating slots: two, but of a job of one strip, which has no other to
    /// alternate with (its row, weight and statistic slots are the next job's).
    buffers: u64,
    x: u32,
    y: u32,
    w: u32,
    stat: u32,
    out: u32,
    sems: SfpuSemaphores,
}

fn plan(ht: usize) -> Result<Slots> {
    let arena = crate::l1::arena();
    let bw = strip_width(ht, arena.len()).ok_or_else(|| {
        TensorError::Shape(format!(
            "a streamed norm: {} columns do not fit the {}-byte arena",
            ht * 32,
            arena.len()
        ))
    })?;
    let strips = ht.div_ceil(bw);
    let buffers = if strips > 1 { 2 } else { 1 };
    let ring = buffers * bw as u64 * TILE_SLOT;
    let mut req = Requirements::new(1);
    let x = req.scratch("hc_wn x_buf", ht as u64 * TILE_SLOT, 64, 0..1);
    let y = req.scratch("hc_wn y_ring", ring, 64, 0..1);
    let w = req.scratch("hc_wn w_slot", TILE_SLOT, 64, 0..1);
    let stat = req.scratch("hc_wn stat_slot", TILE_SLOT, 64, 0..1);
    let out = req.scratch("hc_wn out_ring", ring, 64, 0..1);
    let unpacked = req.semaphore("hc_wn unpacked", 0, 0..1);
    let computed = req.semaphore("hc_wn computed", 0, 0..1);
    let free = req.semaphore("hc_wn free", 1, 0..1);
    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(format!("a streamed norm's L1 plan: {e}")))?;
    let slots = Slots {
        bw,
        strips,
        buffers,
        x: plan.addr(x),
        y: plan.addr(y),
        w: plan.addr(w),
        stat: plan.addr(stat),
        out: plan.addr(out),
        sems: SfpuSemaphores {
            unpacked: plan.semaphore(unpacked),
            computed: plan.semaphore(computed),
            free: plan.semaphore(free),
        },
    };
    let _ = Placed::new(Arc::new(req), plan, 0);
    Ok(slots)
}

impl Slots {
    /// Batch `batch`'s strip of the ring at `ring`.
    fn turn(&self, ring: u32, batch: usize) -> u32 {
        slot(ring, (batch as u64 % self.buffers) as usize * self.bw)
    }

    /// The kernel of batch `batch`.
    fn kernel(&self, programs: Programs, batch: usize) -> Step {
        let sems = self.sems;
        let init = [(sems.unpacked, 0), (sems.computed, 0), (sems.free, 1)];
        let half = (self.strips > 1).then_some((batch % 2) as u8);
        Step::kernel(programs, init.map(|(sem, n)| (sem, n, 15)).to_vec(), half)
    }
}

/// Tiles of a job left to the tail.
#[derive(Clone, Copy)]
struct Left {
    row: usize,
    group: usize,
    /// The first of them in the group, and how many.
    first: usize,
    tiles: usize,
}

/// The strips of a streamed norm's jobs. A job's batches are its kernels in order, each with its two lists.
struct Strips<'a> {
    of: Norm<'a>,
    at: Slots,
    ht: usize,
    fault: Option<WriteNormFault>,
    x_next: Option<&'a DramTensor>,
    xn: &'a DramTensor,
    /// The deferred jobs' statistics, tile `(tile row, group)`.
    stats: Option<&'a DramTensor>,
    /// The programs of each distinct strip: most jobs' are alike.
    sums: HashMap<Phase0, Programs>,
    scales: HashMap<Phase1, Programs>,
}

impl Strips<'_> {
    /// `items` jobs over `all` units, a unit's in one, those with a job more than the others leaving their
    /// last `deferred` Phase 1 strips; and what they leave.
    fn jobs(&mut self, [items, all, deferred]: [usize; 3]) -> Result<(Vec<Job>, Vec<Left>)> {
        let mt = items / self.of.groups;
        let (units, strips) = (all.min(items), self.at.strips);
        // Consecutive tile rows of a group go to one unit, so its Phase 0 programs repeat.
        let mut per_unit: Vec<Vec<usize>> = vec![Vec::new(); units];
        for item in 0..items {
            per_unit[item * units / items].push(item);
        }
        let mut jobs = Vec::with_capacity(units);
        let mut left = Vec::new();
        for mine in per_unit {
            let extra = mine.len() > items / all;
            let mut keep = mine.len() * strips - if extra { deferred } else { 0 };
            let mut job = Job::new();
            for item in mine {
                let (group, row) = (item / mt, item % mt);
                let kept = keep.min(strips);
                keep -= kept;
                for strip in 0..strips {
                    self.sum(&mut job, [row, group, strip], kept < strips)?;
                }
                // The strips kept are the job's last: the next job's first is read into its first slots
                // while the kernel before runs.
                for strip in 0..strips {
                    if strip < strips - kept {
                        left.extend(self.leave([row, group, strip]));
                    } else {
                        self.scale(&mut job, [row, group, strip])?;
                    }
                }
            }
            jobs.push(job);
        }
        Ok((jobs, left))
    }

    /// Strip `strip`'s first tile in its group, and its tiles.
    fn tiles(&self, strip: usize) -> (usize, usize) {
        let first = strip * self.at.bw;
        (first, self.at.bw.min(self.ht - first))
    }

    /// Phase 0 of a strip: its tiles into L1 (and `x_next`), and after the last the statistic into its slot,
    /// and to the tail where the job is `deferred`.
    fn sum(&mut self, job: &mut Job, strip: [usize; 3], deferred: bool) -> Result<()> {
        let ([row, group, n], at) = (strip, &self.at);
        let (j0, cols) = self.tiles(n);
        let batch = job.len() / 3;
        let Norm { x, write, eps, .. } = self.of;
        let live_rows = (x.rows - row * 32).min(32) as u32;
        let last = n + 1 == at.strips;
        let phase = Phase0 {
            x_at: slot(at.x, j0),
            inject: write.map(|_| Inject {
                y_at: at.turn(at.y, batch),
                w_at: at.w,
                stream: group as u32,
            }),
            stat_at: at.stat,
            cols,
            first: n == 0,
            finalize: last.then_some((self.ht * 32, eps.into(), live_rows)),
            sems: at.sems,
            skip_w: self.fault == Some(WriteNormFault::SkipWeight),
        };
        let key = phase.key();
        let programs = match self.sums.get(&key) {
            Some(made) => made.clone(),
            None => {
                let made = key.programs()?;
                self.sums.insert(key, made.clone());
                made
            }
        };

        let first = group * self.ht + j0;
        let mut gather = Vec::new();
        if let (0, Some(Residual { w, .. })) = (n, write) {
            let tile = w.tile(row, 0);
            gather.push(
                words::Move {
                    op: words::MoveOp::Read,
                    channel: u32::from(tile.channel().index()),
                    port: 0,
                    offset: tile.offset32(),
                    l1: at.w,
                    len: tile.len32(),
                }
                .encode(),
            );
        }
        gather.extend(read_run(x, row * x.grid()[1] + first, cols, phase.x_at));
        if let (Some(Residual { y, .. }), Some(i)) = (write, phase.inject) {
            gather.extend(read_run(y, row * y.grid()[1] + j0, cols, i.y_at));
        }
        let mut scatter = match self.x_next {
            Some(t) => write_tiles(t, row, first, cols, phase.x_at),
            None => Vec::new(),
        };
        if let (true, true, Some(t)) = (last, deferred, self.stats) {
            scatter.extend(write_tiles(t, row, group, 1, at.stat));
        }
        let names = ListNames {
            reads: match write {
                Some(_) => "hc_wn p0 read",
                None => "grouped norm p0 read",
            },
            writes: "hc_wn p0 write x_next",
        };
        let kernel = at.kernel(programs, batch);
        push_block(job, names, gather, [kernel].into_iter(), scatter);
        Ok(())
    }

    /// Phase 1 of a strip, from where Phase 0 left it and the statistic.
    fn scale(&mut self, job: &mut Job, [row, group, n]: [usize; 3]) -> Result<()> {
        let (j0, cols) = self.tiles(n);
        let batch = job.len() / 3;
        let at = &self.at;
        let first = group * self.ht + j0;
        let (reads, scale) = self.of.scale.read(first, cols, at.turn(at.y, batch));
        let slots = [slot(at.x, j0), scale.first, at.stat, at.turn(at.out, batch)];
        let names = ListNames {
            reads: "hc_wn p1 read scale",
            writes: "hc_wn p1 write xn",
        };
        let writes = write_tiles(self.xn, row, first, cols, slots[3]);
        let programs = self.scale_programs(slots, scale.step, cols)?;
        let kernel = self.at.kernel(programs, batch);
        push_block(job, names, reads, [kernel].into_iter(), writes);
        Ok(())
    }

    /// A strip's tiles for the tail, in pieces.
    fn leave(&self, [row, group, n]: [usize; 3]) -> impl Iterator<Item = Left> {
        let (j0, cols) = self.tiles(n);
        (0..cols).step_by(TAIL_TILES).map(move |j| Left {
            row,
            group,
            first: j0 + j,
            tiles: TAIL_TILES.min(cols - j),
        })
    }

    fn scale_programs(&mut self, at: [u32; 4], scale_step: u64, cols: usize) -> Result<Programs> {
        let phase = Phase1 {
            at,
            scale_step,
            cols,
            sems: self.at.sems,
            skip_scale: self.fault == Some(WriteNormFault::SkipScale),
        };
        if let Some(made) = self.scales.get(&phase) {
            return Ok(made.clone());
        }
        let made = phase.programs()?;
        self.scales.insert(phase, made.clone());
        Ok(made)
    }

    /// The strips left, in pieces, in runs over every one of `all` units.
    fn tail(&mut self, left: &[Left], stats: &DramTensor, all: usize) -> Result<Vec<Job>> {
        NORM_TAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let z = self.x_next.unwrap_or(self.of.x);
        let width = all.min(left.len()).max(1);
        let mut jobs: Vec<Job> = vec![Vec::new(); width];
        for (n, piece) in left.iter().enumerate() {
            let job = &mut jobs[n * width / left.len()];
            let (batch, at) = (job.len() / 3, &self.at);
            // The weight's slot is the second statistic's.
            let stat_at = match batch as u64 % at.buffers {
                0 => at.stat,
                _ => at.w,
            };
            let (row, first, cols) = (piece.row, piece.group * self.ht + piece.first, piece.tiles);
            let (scale_reads, scale) = self.of.scale.read(first, cols, at.turn(at.y, batch));
            let slots @ [x_at, _, _, out_at] = [
                at.turn(at.x, batch),
                scale.first,
                stat_at,
                at.turn(at.out, batch),
            ];
            let of = statistic_of(left, n);
            let mut reads = read_run(z, row * z.grid()[1] + first, cols, x_at);
            let stat = of.row * stats.grid()[1] + of.group;
            reads.extend(read_run(stats, stat, 1, stat_at));
            reads.extend(scale_reads);
            let writes = write_tiles(self.xn, row, first, cols, out_at);
            let names = ListNames {
                reads: "hc_wn tail read",
                writes: "hc_wn tail write xn",
            };
            let programs = self.scale_programs(slots, scale.step, cols)?;
            let kernel = self.at.kernel(programs, batch);
            push_block(job, names, reads, [kernel].into_iter(), writes);
        }
        Ok(jobs)
    }
}

/// Whose statistic piece `n` of `left` takes: its own, but in a gate's negative control
/// (`probe_norm_tail_wrong_statistic`).
fn statistic_of(left: &[Left], n: usize) -> Left {
    if !TAIL_WRONG_STATISTIC.on() {
        return left[n];
    }
    let own = (left[n].row, left[n].group);
    let others = left[n + 1..].iter().chain(&left[..n]);
    let other = others.copied().find(|l| (l.row, l.group) != own);
    other.unwrap_or(left[n])
}
