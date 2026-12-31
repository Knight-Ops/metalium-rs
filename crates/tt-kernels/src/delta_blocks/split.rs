//! The raw rule in two stages (`delta_blocks_split`)
//!
//! `delta_blocks_raw` is one job a (value head, slice of its columns), so a chunk's blocks run one
//! after another on at most `vh * vd / 32` units. Of a block's kernels only the recurrence reads the
//! state: the rest is one item a (value head, block), dealt over every unit in a first op, and the
//! recurrence alone is the second. The kernels, their order within a block and so every bit are
//! `delta_blocks_raw`'s.

use std::ops::Range;
use std::sync::Arc;
use tt_isa::backend::Gpr;

use tt_isa::dm::TILE_SLOT;
use tt_isa::tile::L1Format;

use super::raw::{fits_raw, plan_raw_slots, RawRule};
use super::raw_kernels::{raw_kernels, RAW_A_GPR, RAW_B_GPR, RAW_OUT_GPR};
use super::{fits, kernels, plan_slots, shape_error, slices, Slots, BLOCK};
use crate::job::{push_block, read_tiles, write_tiles, Entry, ListNames};
use crate::matmul::Arithmetic;
use crate::memo::{Keep, KeptPrograms};
use crate::sfpu::kernel as sk;
use crate::sfpu_roles::SfpuRoles;
use crate::tensor::{share_semaphore_init, DramAlloc, DramTensor, Job, Result, Step, Work};

/// `prep_g`, `masks`, `kbeta`, `rw`, `ru`, `qg`, `kd_tmp`, `ap`, `mask_a`, `mask_p`, `kdt` and the
/// solve: what [`raw_kernels`] runs before a block's recurrence.
const WIDE_KERNELS: usize = 12;

/// Gate-only: whether [`delta_blocks_split`] runs (1), never (2), or where it pays (0).
static SPLIT_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Force the raw rule's two stages on or off, or `None` for the choice. The same bits either way:
/// for gates and timing.
#[doc(hidden)]
pub fn probe_delta_split(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    SPLIT_PROBE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The wide stage's tiles of a (value head, block), in one tile row of the tensor between the
/// stages: `W | U` (`kt + vt`), `Qg` (`kt`), `P`, `Kd^T` (`kt`), `gamma`.
#[derive(Copy, Clone, Debug)]
struct Wide {
    kt: usize,
    vt: usize,
}

impl Wide {
    fn u(self) -> usize {
        self.kt
    }
    fn qg(self) -> usize {
        self.kt + self.vt
    }
    fn p(self) -> usize {
        self.qg() + self.kt
    }
    fn kdt(self) -> usize {
        self.p() + 1
    }
    fn gamma(self) -> usize {
        self.kdt() + self.kt
    }
    fn tiles(self) -> usize {
        self.gamma() + 1
    }
}

/// `S = gamma S + D` over `tiles` tiles in place (`gamma`'s column broadcast): `MUL` then `ADD` of
/// [`build_kernels`]' decay and add, the product kept in a register between them.
///
/// [`build_kernels`]: super::build_kernels
fn decay_add_math() -> crate::code::Code {
    use crate::sfpu::{Format, LReg, Program};
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, sk::A_ROW + o);
        p.load(LReg::L1, Format::Fp32, sk::C_ROW + o);
        p.mul(LReg::L0, LReg::L1, LReg::L0);
        p.load(LReg::L1, Format::Fp32, sk::B_ROW + o);
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, sk::OUT_ROW + o);
    });
    p.finish_code()
}

/// `S = S gamma + D` over `tiles` tiles, `D` the outer product's.
fn decay_add_step(keep: &Keep, at: &Slots, tiles: usize) -> Result<Step> {
    const STRIDE_GPR: Gpr = Gpr::R36;
    const PACK_STRIDE_GPR: Gpr = Gpr::R38;
    let planned = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
    let stride = crate::datapath::tile_base_units(TILE_SLOT);
    let mut roles = SfpuRoles::new(at.s, planned.sems);
    // One pass needs no loop.
    let times = (tiles > 1).then_some(tiles);

    roles.unpack.set(STRIDE_GPR, stride);
    roles.unpack.read_from(RAW_A_GPR, at.s, stride);
    roles.unpack.read_from(RAW_B_GPR, at.outer, stride);
    // `gamma`'s tile once, with `Dst` free, then the tiles.
    roles.unpacks(None, |unpack| {
        unpack.unpack_tile(RAW_OUT_GPR, at.gamma, sk::C_ROW);
    });
    roles.unpacks(times, |unpack| {
        unpack.unpack(RAW_A_GPR, Some(STRIDE_GPR), sk::A_ROW);
        unpack.unpack(RAW_B_GPR, Some(STRIDE_GPR), sk::B_ROW);
    });

    let of_gamma = [planned.sems.unpacked, planned.sems.free];
    roles.computes_between(of_gamma, None, |math| {
        let mut spread = crate::sfpu::Program::with_policy(crate::sfpu::LoopPolicy::Unrolled);
        spread.broadcast_col0(sk::C_ROW);
        math.extend(spread.finish());
    });
    roles.computes(times, |math| math.code(&decay_add_math()));

    roles.pack.set(PACK_STRIDE_GPR, stride);
    roles.pack.write_from(RAW_OUT_GPR, at.s, stride);
    roles.packs(times, |pack| {
        let format = L1Format::Fp32;
        pack.pack(RAW_OUT_GPR, Some(PACK_STRIDE_GPR), sk::OUT_ROW, format);
    });
    let roles = roles.finish("decay_add").map_err(shape_error)?;
    Ok(Step::kernel(keep.programs(roles), planned.init, None))
}

/// The recurrence's kernels for `[kt, vt]`: `W S`, `V'`, the outputs, `Kd^T V'` and
/// [`decay_add_step`], over [`plan_slots`]' slots.
fn recurrence_kernels(tiles: [usize; 2], how: Arithmetic) -> Result<Arc<Vec<Step>>> {
    static KEPT: KeptPrograms<([usize; 2], Arithmetic), Arc<Vec<Step>>> =
        KeptPrograms::new("delta block recurrence kernels");
    KEPT.get_or_try_build((tiles, how), (), |keep, &(tiles, how), ()| {
        build_recurrence(keep, tiles, how).map(Arc::new)
    })
}

fn build_recurrence(keep: &Keep, tiles: [usize; 2], how: Arithmetic) -> Result<Vec<Step>> {
    let [kt, vt] = tiles;
    let at = plan_slots(tiles).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let all = kernels(tiles, how)?;
    let [_solve, ws, sub, o, _decay, outer, _add] = &all[..] else {
        return Err(shape_error("not seven kernels a block"));
    };
    let decay_add = decay_add_step(keep, &at, kt * vt)?;
    Ok(vec![
        ws.clone(),
        sub.clone(),
        o.clone(),
        outer.clone(),
        decay_add,
    ])
}

/// Whether [`delta_blocks_split`] beats [`delta_blocks_raw`] for `nb` blocks of `vh` heads in
/// `jobs` recurrence jobs on `units` units: from two blocks, where units would stand idle. At
/// Qwen4's shape on card 0 (performance contract, `step428_delta_wy_raw::probe_delta_split_times`,
/// 1798053482), one stage against two, us: one block 134.4 / 138.8, two 208.3 / 159.9, eight
/// 699.9 / 434.5, 32 2,674.0 / 1,242.8, 64 5,291.0 / 2,375.8.
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
pub(crate) fn split_pays(nb: usize, jobs: usize, units: usize) -> bool {
    match SPLIT_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => nb >= 2 && jobs < units,
    }
}

/// Whether both of [`delta_blocks_split`]'s stages fit L1 for heads of `[kd, vd]` whose recurrence
/// takes `job_vd` columns a job.
pub(crate) fn fits_split([kd, vd]: [usize; 2], job_vd: usize) -> bool {
    fits_raw([kd, vd]) && fits([kd, job_vd])
}

/// What [`delta_blocks_split`] returns: the wide stage, the recurrence (whose `Work::out` is the
/// rule's output), the state where the caller gave none to write, and the tensor between the
/// stages, the caller's to free once both are queued.
pub struct SplitWork {
    pub wide: Vec<crate::tensor::Job>,
    pub wide_desc: crate::graph::OpDesc,
    pub recurrence: Work,
    /// What the recurrence plans of L1, to note once the wide stage is submitted
    /// (`crate::l1::note_planned`): a capture keeps it an op.
    pub(crate) recurrence_planned: crate::l1::Planned,
    pub fresh: Option<DramTensor>,
    pub between: DramTensor,
}

/// [`delta_blocks_raw`], bit for bit, as two ops: its wide part, an item a (value head, block), over
/// `units` units; then the recurrence, a job a (value head, slice of its columns).
///
/// Both stages keep two batches in flight. The wide stage reads an item's rows while the item
/// before is in its solve, which reads none of their slots. The recurrence reads each operand of
/// the next block once this block's last kernel on its slot is done.
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
pub fn delta_blocks_split(
    alloc: &mut DramAlloc,
    operands: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    dims: [usize; 4],
    how: Arithmetic,
    units: usize,
) -> Result<SplitWork> {
    let rule = RawRule::checked(operands, s_out, dims, how.route)?;
    let [s, q, k, v, g, beta] = operands;
    let (heads, kd) = (rule.heads, rule.kd);
    let split = slices(heads, [kd, rule.vd], units.max(1));
    let vd = rule.vd / split;
    if !fits_split([kd, rule.vd], vd) {
        return Err(shape_error(format!(
            "raw [{kd}, {}] in two stages does not fit L1",
            rule.vd
        )));
    }

    let mut make = |rows: usize, cols: usize| DramTensor::alloc(alloc, rows, cols);
    let out = make(q.rows, heads * rule.vd)?;
    let fresh = match s_out {
        Some(_) => None,
        None => Some(make(s.rows, s.cols)?),
    };
    let columns = Wide {
        kt: kd / 32,
        vt: rule.vd / 32,
    };
    let between = make(heads * rule.blocks * BLOCK, columns.tiles() * 32)?;
    let s_to = s_out.or(fresh.as_ref()).expect("a state to write");

    let stages = Stages {
        rule,
        how,
        columns,
        between: &between,
    };
    let wide = stages.wide(units)?;
    let (jobs, recurrence_planned) = stages.recurrence(vd, &out, s_to)?;
    let wide_desc = crate::graph::OpDesc::new("delta_wy_wide", [q, k, v, g, beta], [&between]);
    let desc = crate::graph::OpDesc::new("delta_wy_recurrence", [s, &between], [&out, s_to]);
    Ok(SplitWork {
        wide,
        wide_desc,
        recurrence: Work { desc, out, jobs },
        recurrence_planned,
        fresh,
        between,
    })
}

/// The two stages of [`delta_blocks_split`], and what lies between them: a head's block a tile row of
/// `between`, its results side by side as `columns` says.
struct Stages<'a> {
    rule: RawRule<'a>,
    how: Arithmetic,
    columns: Wide,
    between: &'a DramTensor,
}

impl Stages<'_> {
    /// Where the `n` tiles from tile `first` of block `b` of head `h` lie in `between`, and their extent.
    fn place(&self, [h, b]: [usize; 2], first: usize, n: usize) -> [[usize; 2]; 2] {
        let row = (h * self.rule.blocks + b) * BLOCK;
        [[row, 32 * first], [BLOCK, 32 * n]]
    }

    /// Everything of a block that reads no state, an item a (value head, block).
    fn wide(&self, units: usize) -> Result<Vec<Job>> {
        let (rule, z) = (&self.rule, &self.columns);
        let tiles = [z.kt, z.vt];
        let raw = plan_raw_slots(tiles).ok_or_else(|| shape_error("a wide item's slots"))?;
        let items = rule.heads * rule.blocks;
        let units = units.max(1).min(items);
        let mut jobs: Vec<Job> = vec![Vec::new(); units];
        for item in 0..items {
            // A head's blocks in a row: a unit runs one head's programs (its column of `g`), or two.
            let block @ [h, _] = [item / rule.blocks, item % rule.blocks];
            let steps = raw_kernels(tiles, (h % 32) as u32, self.how)?;
            let mut gather = rule.read_block(&raw, block, &(0..rule.vd))?;
            let to = |first: usize, n: usize, slot: u32, what: &str| {
                let [at, extent] = self.place(block, first, n);
                write_tiles(self.between, at, extent, slot, what)
            };
            for (n, kernel) in steps[..WIDE_KERNELS].iter().enumerate() {
                // Each result once its kernel has packed it, so that it is written out before the
                // next item's kernels come round to its slot.
                let scatter = match n {
                    0 => to(z.gamma(), 1, raw.inner.gamma, "a block's gamma")?.to_vec(),
                    5 => to(z.qg(), z.kt, raw.inner.qg, "a block's Qg")?.to_vec(),
                    9 => to(z.p(), 1, raw.inner.p, "a block's P")?.to_vec(),
                    10 => to(z.kdt(), z.kt, raw.inner.kdt, "a block's Kd^T")?.to_vec(),
                    11 => to(0, z.kt + z.vt, raw.inner.w, "a block's W and U")?.to_vec(),
                    _ => Vec::new(),
                };
                let job = &mut jobs[item * units / items];
                push_in_turn(job, WIDE, kernel, std::mem::take(&mut gather), scatter);
            }
        }
        jobs.iter_mut().for_each(share_semaphore_init);
        Ok(jobs)
    }

    /// The recurrence, a job a (value head, slice of `vd` of its columns), and what it plans of L1.
    fn recurrence(
        &self,
        vd: usize,
        out: &DramTensor,
        s_out: &DramTensor,
    ) -> Result<(Vec<Job>, crate::l1::Planned)> {
        let tiles = [self.columns.kt, vd / 32];
        let at = plan_slots(tiles).ok_or_else(|| shape_error("a job does not fit L1"))?;
        // Its kernels' plan is not the wide stage's, whose op is submitted first.
        let wide_planned = crate::l1::take_planned();
        let steps = recurrence_kernels(tiles, self.how);
        let planned = crate::l1::take_planned();
        crate::l1::note_planned(wide_planned);
        let steps = steps?;
        let split = self.rule.vd / vd;
        let mut jobs = Vec::with_capacity(self.rule.heads * split);
        for h in 0..self.rule.heads {
            for slice in 0..split {
                let cols = slice * vd..(slice + 1) * vd;
                jobs.push(self.recurrence_job(&at, &steps, h, cols, [out, s_out])?);
            }
        }
        Ok((jobs, planned))
    }

    /// Head `h`'s recurrence over its columns `cols`, block after block.
    fn recurrence_job(
        &self,
        at: &Slots,
        steps: &[Step],
        h: usize,
        cols: Range<usize>,
        [out, s_out]: [&DramTensor; 2],
    ) -> Result<Job> {
        let (rule, z) = (&self.rule, &self.columns);
        let from = |b: usize, first: usize, n: usize, to: u32| {
            let [place, extent] = self.place([h, b], first, n);
            read_tiles(self.between, place, extent, to, "a block's wide results")
        };
        // Block `b`'s operands, by the kernel of the block before (or of its own) whose gather
        // reads them: the kernel running then is past them.
        let w = |b| from(b, 0, z.kt, at.w);
        let u = |b| from(b, z.u() + cols.start / 32, cols.len() / 32, at.u);
        let qg = |b| from(b, z.qg(), z.kt, at.qg);
        let p = |b| from(b, z.p(), 1, at.p);
        let kdt = |b| from(b, z.kdt(), z.kt, at.kdt);
        let gamma = |b| from(b, z.gamma(), 1, at.gamma);
        let mut job = Vec::with_capacity(3 * steps.len() * rule.blocks);
        for b in 0..rule.blocks {
            let next = b + 1 < rule.blocks;
            for (n, kernel) in steps.iter().enumerate() {
                let mut gather: Vec<Entry> = Vec::new();
                match n {
                    0 if b == 0 => {
                        gather.extend(rule.read_state(h, &cols, at.s)?);
                        for part in [w(0)?, u(0)?, qg(0)?, p(0)?, kdt(0)?, gamma(0)?] {
                            gather.extend(part);
                        }
                    }
                    0 => gather.extend(kdt(b)?),
                    1 if b > 0 => gather.extend(gamma(b)?),
                    2 if next => gather.extend(w(b + 1)?),
                    3 if next => gather.extend(u(b + 1)?),
                    4 if next => {
                        gather.extend(qg(b + 1)?);
                        gather.extend(p(b + 1)?);
                    }
                    _ => {}
                }
                let mut scatter: Vec<Entry> = Vec::new();
                if n == 2 {
                    scatter.extend(rule.write_block(out, [h, b], &cols, at.o)?);
                }
                if n + 1 == steps.len() && !next {
                    scatter.extend(rule.write_state(s_out, h, &cols, at.s)?);
                }
                push_in_turn(&mut job, RECURRENCE, kernel, gather, scatter);
            }
        }
        share_semaphore_init(&mut job);
        Ok(job)
    }
}

const WIDE: ListNames = ListNames {
    reads: "delta rule wide gather",
    writes: "delta rule wide scatter",
};
const RECURRENCE: ListNames = ListNames {
    reads: "delta rule recurrence gather",
    writes: "delta rule recurrence scatter",
};

/// `kernel` between its lists at the end of `job`, in the half the kernel before it did not take.
fn push_in_turn(
    job: &mut Job,
    names: ListNames,
    kernel: &Step,
    gather: Vec<Entry>,
    scatter: Vec<Entry>,
) {
    let half = (job.len() / 3 % 2) as u8;
    let kernel = kernel.clone().in_half(half);
    push_block(job, names, gather, [kernel].into_iter(), scatter);
}
