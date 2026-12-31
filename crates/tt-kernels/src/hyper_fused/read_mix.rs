//! The hyper-connection's read: the streams gated and averaged.

use std::sync::Arc;

use tt_isa::dm::TILE_SLOT;
use tt_isa::tile::L1Format;

use super::{
    read_mix_fault, read_run, write_tiles, ReadMixFault, ReadMixWork, A_GPR, B_GPR, C_GPR, OUT_GPR,
    PACK_STRIDE_GPR, UNPACK_STRIDE_GPR,
};
use crate::code::{LoopedRoles, Programs};
use crate::datapath::tile_base_units;
use crate::graph::OpDesc;
use crate::job::{gather_of_block, push_block, unread_row, Entry, ListNames};
use crate::l1::{Placed, Requirements};
use crate::matmul::{
    Arithmetic, BlockKernel, MatmulSemaphores, PackLayout, ResidentBlock, SrcRoute,
};
use crate::memo::KeptPrograms;
use crate::sfpu::kernel::{SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use crate::sfpu::{self, Format, LReg, Program};
use crate::sfpu_roles::SfpuRoles;
use crate::tensor::{DramAlloc, DramTensor, Elem, Job, Layout, Result, Step, TensorError};

/// Math program for [`hyper_read_mix`] accumulation:
/// `g = sigmoid(A) * B` (+ `C` if `add_prev`, * `inv_s` if `Some(inv_s)`).
pub(crate) fn mix_accum_math(
    add_prev: bool,
    inv_s: Option<f32>,
    skip_sigmoid: bool,
    drop_this: bool,
) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        if drop_this {
            if add_prev {
                p.load(LReg::L2, Format::Fp32, C_ROW + o);
            } else {
                p.loadi_bits(LReg::L2, 0);
            }
        } else {
            p.load(LReg::L0, Format::Fp32, A_ROW + o);
            if skip_sigmoid {
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L0, LReg::L1, LReg::L2);
            } else {
                sfpu::ops::sigmoid_program(p, SPILL_ROW + o);
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L7, LReg::L1, LReg::L2);
            }
            if add_prev {
                p.load(LReg::L0, Format::Fp32, C_ROW + o);
                p.add(LReg::L0, LReg::L2, LReg::L2);
            }
        }
        if let Some(inv) = inv_s {
            p.loadi(LReg::L3, inv);
            p.mul(LReg::L2, LReg::L3, LReg::L2);
        }
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// What decides the programs of an accumulation step: the tiles and their slots, what it adds to and
/// divides by, and the gate's controls.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Accumulation {
    logits_at: u32,
    xn_at: u32,
    acc_at: u32,
    cols: usize,
    add_prev: bool,
    /// The last of so many streams: their mean.
    mean_of: Option<usize>,
    sems: SfpuSemaphores,
    skip_sigmoid: bool,
    drop_this: bool,
}

impl Accumulation {
    fn roles(&self) -> Result<LoopedRoles> {
        let stride = tile_base_units(TILE_SLOT);
        let tiles = Some(self.cols);
        let mut roles = SfpuRoles::new(self.logits_at, self.sems);

        let mut operands = vec![(A_GPR, self.logits_at, A_ROW), (B_GPR, self.xn_at, B_ROW)];
        if self.add_prev {
            operands.push((C_GPR, self.acc_at, C_ROW));
        }
        roles.unpack.set(UNPACK_STRIDE_GPR, stride);
        for &(gpr, at, _) in &operands {
            roles.unpack.read_from(gpr, at, stride);
        }
        roles.unpacks(tiles, |unpack| {
            for &(gpr, _, row) in &operands {
                unpack.unpack(gpr, Some(UNPACK_STRIDE_GPR), row);
            }
        });

        roles.computes(tiles, |math| math.code(&self.math()));

        roles.pack.set(PACK_STRIDE_GPR, stride);
        roles.pack.write_from(OUT_GPR, self.acc_at, stride);
        roles.packs(tiles, |pack| {
            pack.pack(OUT_GPR, Some(PACK_STRIDE_GPR), OUT_ROW, L1Format::Fp32);
        });
        roles
            .finish("hyper_read_mix sfpu")
            .map_err(TensorError::Shape)
    }

    fn math(&self) -> crate::code::Code {
        let inv_s = self.mean_of.map(|streams| 1.0 / streams as f32);
        mix_accum_math(self.add_prev, inv_s, self.skip_sigmoid, self.drop_this)
    }

    fn programs(self) -> Result<Programs> {
        static KEPT: KeptPrograms<Accumulation, Programs> =
            KeptPrograms::new("stream mix programs");
        KEPT.get_or_try_build(self, (), |keep, k, ()| Ok(keep.programs(k.roles()?)))
    }
}

/// What a mix reads: `m_low` `[t, r]`, `w_up` `[r, streams h]` and `xn` `[t, streams h]`.
#[derive(Clone, Copy)]
struct Operands<'a> {
    m_low: &'a DramTensor,
    w_up: &'a DramTensor,
    xn: &'a DramTensor,
    streams: usize,
}

impl Operands<'_> {
    fn check(&self, route: SrcRoute) -> Result<()> {
        let &Operands {
            m_low,
            w_up,
            xn,
            streams,
        } = self;
        let b_edge = route.packed_b().map_or(Elem::F32, Elem::Packed);
        m_low.expect("hyper_read_mix m_low", Elem::F32)?;
        w_up.expect("hyper_read_mix w_up", b_edge)?;
        xn.expect("hyper_read_mix xn", Elem::F32)?;
        if route.packed_a().is_some() {
            return Err(TensorError::Shape(
                "hyper_read_mix expects F32 m_low input".into(),
            ));
        }
        let (t_rows, r_cols) = (m_low.rows, m_low.cols);
        let width = xn.cols;
        if streams == 0
            || width == 0
            || width % streams != 0
            || (width / streams) % 32 != 0
            || r_cols == 0
            || r_cols % 32 != 0
            || xn.rows != t_rows
            || w_up.rows != r_cols
            || w_up.cols != width
        {
            return Err(TensorError::Shape(format!(
                "hyper_read_mix shape mismatch: m=[{t_rows},{r_cols}] w_up=[{},{}] xn=[{},{}] S={streams}",
                w_up.rows, w_up.cols, xn.rows, xn.cols
            )));
        }
        Ok(())
    }

    /// The tiles of a stream's width, and the inner tiles of its product.
    fn tiles(&self) -> [usize; 2] {
        [self.xn.cols / self.streams / 32, self.m_low.cols / 32]
    }
}

/// Bytes of L1 a job takes whatever its columns, and for each of its columns of tiles.
pub(super) fn mix_bytes(rt: usize, streams: usize, b_slot: u32) -> [u64; 2] {
    [
        rt as u64 * TILE_SLOT + 512,
        streams as u64 * rt as u64 * u64::from(b_slot) + 3 * TILE_SLOT,
    ]
}

/// The widest a job's columns of tiles are, of `ht`.
pub(super) fn mix_widest(ht: usize) -> usize {
    ht.min(4)
}

/// A job's slots.
struct Slots {
    /// Every stream's `W_up`, the job's columns of it.
    w: u32,
    m: u32,
    logits: u32,
    xn: u32,
    acc: u32,
    product: MatmulSemaphores,
    accumulate: SfpuSemaphores,
}

fn plan(bw: usize, rt: usize, streams: usize, b_slot: u32) -> Result<Slots> {
    let [bw, rt, streams] = [bw, rt, streams].map(|n| n as u64);
    let mut req = Requirements::new(3);
    let w = req.scratch(
        "hc_rm w_buf",
        streams * rt * bw * u64::from(b_slot),
        64,
        0..3,
    );
    let m = req.scratch("hc_rm m_buf", rt * TILE_SLOT, 64, 1..3);
    let logits = req.scratch("hc_rm logits", bw * TILE_SLOT, 64, 1..3);
    let xn = req.scratch("hc_rm xn_buf", bw * TILE_SLOT, 64, 2..3);
    let acc = req.scratch("hc_rm acc_buf", bw * TILE_SLOT, 64, 2..3);
    let product = MatmulSemaphores::declare(&mut req, 1..3);
    let unpacked = req.semaphore("hc_rm sf unpacked", 0, 1..3);
    let computed = req.semaphore("hc_rm sf computed", 0, 1..3);
    let free = req.semaphore("hc_rm sf free", 1, 1..3);
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(format!("hyper_read_mix L1 plan: {e}")))?;
    let slots = Slots {
        w: plan.addr(w),
        m: plan.addr(m),
        logits: plan.addr(logits),
        xn: plan.addr(xn),
        acc: plan.addr(acc),
        product: MatmulSemaphores::planned(&plan, product),
        accumulate: SfpuSemaphores {
            unpacked: plan.semaphore(unpacked),
            computed: plan.semaphore(computed),
            free: plan.semaphore(free),
        },
    };
    let _ = Placed::new(Arc::new(req), plan, 0);
    Ok(slots)
}

/// Fused L1-resident `mixed = mean_s(sigmoid(m_low @ W_up_s) * xn_s)`.
pub(crate) fn hyper_read_mix(
    alloc: &mut DramAlloc,
    m_low: &DramTensor,
    w_up: &DramTensor,
    xn: &DramTensor,
    streams: usize,
    how: Arithmetic,
    units: usize,
) -> Result<ReadMixWork> {
    let of = Operands {
        m_low,
        w_up,
        xn,
        streams,
    };
    of.check(how.route)?;
    let ([ht, rt], mt) = (of.tiles(), m_low.rows.div_ceil(32));
    let arena = crate::l1::arena();
    let base = crate::l1::address(arena.base);
    let b_slot = how.route.b_slot();
    // `W_up`'s block of `cols` columns, at no plan's slots yet.
    let block = |cols: usize| ResidentBlock {
        kt: rt,
        cols,
        a_at: base,
        b_at: base,
        out_at: base,
        route: how.route,
        fidelity: how.fidelity,
        b_by_column: w_up.placement.layout() == Layout::ByColumn,
        pack: PackLayout::Tiles,
        sems: MatmulSemaphores::UNPLANNED,
    };
    // The widest power of two that fits L1 and the program cache.
    let [fixed, per_col] = mix_bytes(rt, streams, b_slot);
    let bw = (0..=mix_widest(ht).ilog2())
        .rev()
        .map(|log| 1usize << log)
        .filter(|&bw| fixed + bw as u64 * per_col <= arena.len())
        .find(|&bw| block(bw).admitted())
        .ok_or_else(|| {
            TensorError::Shape(format!(
                "hyper_read_mix: H={} R={} S={streams} does not fit {}-byte arena/cache",
                ht * 32,
                rt * 32,
                arena.len()
            ))
        })?;
    let at = plan(bw, rt, streams, b_slot)?;

    // Columns in blocks of `bw`, and rows in as many groups as fill `units`.
    let columns: Vec<(usize, usize)> = (0..ht)
        .step_by(bw)
        .map(|j0| (j0, bw.min(ht - j0)))
        .collect();
    let units = units.max(1);
    let row_groups = (units / columns.len()).clamp(1, mt);
    let active = units.min(columns.len() * row_groups);
    let mut jobs: Vec<Job> = vec![Vec::new(); active];

    let out = DramTensor::alloc_elem(alloc, m_low.rows, ht * 32, Elem::F32)?;
    // The kernels of each width, one block after another of one width but the last.
    let mut kernels: Vec<(usize, Vec<StreamKernels>)> = Vec::new();
    for &(_, cols) in &columns {
        if kernels.iter().all(|(of, _)| *of != cols) {
            kernels.push((cols, stream_kernels(&at, block(cols), streams)?));
        }
    }
    for (ci, &(j0, cols)) in columns.iter().enumerate() {
        let (_, kernels) = (kernels.iter().find(|(of, _)| *of == cols)).expect("made above");
        let block = MixBlock {
            of,
            at: &at,
            j0,
            cols,
            kernels,
            out: &out,
        };
        for rg in 0..row_groups {
            let rows = rg * mt / row_groups..(rg + 1) * mt / row_groups;
            if !rows.is_empty() {
                block.push(&mut jobs[(ci * row_groups + rg) % active], rows);
            }
        }
    }

    let desc = OpDesc::new("hyper_read_mix", [m_low, w_up, xn], [&out]);
    Ok(ReadMixWork { out, jobs, desc })
}

/// A stream's product, the block it is of and its kernel, and its accumulation.
struct StreamKernels {
    block: ResidentBlock,
    product: BlockKernel,
    accumulate: Programs,
}

/// Every stream's kernels, for jobs of `block`'s columns.
fn stream_kernels(at: &Slots, block: ResidentBlock, streams: usize) -> Result<Vec<StreamKernels>> {
    let fault = read_mix_fault();
    let mut all: Vec<StreamKernels> = Vec::with_capacity(streams);
    let mut before: Option<Accumulation> = None;
    for s in 0..streams {
        let last = s + 1 == streams;
        let own = ResidentBlock {
            a_at: at.m,
            b_at: at.w + (s * block.kt * block.cols) as u32 * block.route.b_slot(),
            out_at: at.logits,
            sems: at.product,
            ..block
        };
        let step = Accumulation {
            logits_at: at.logits,
            xn_at: at.xn,
            acc_at: at.acc,
            cols: block.cols,
            add_prev: s > 0,
            mean_of: last.then_some(streams),
            sems: at.accumulate,
            skip_sigmoid: fault == Some(ReadMixFault::SkipSigmoid),
            drop_this: last && fault == Some(ReadMixFault::DropLastStream),
        };
        let accumulate = match all.last() {
            Some(k) if before == Some(step) => k.accumulate.clone(),
            _ => step.programs()?,
        };
        before = Some(step);
        all.push(StreamKernels {
            block: own,
            product: own.kernel(),
            accumulate,
        });
    }
    Ok(all)
}

/// `cols` columns of tiles of the result from `j0`, as a job makes them.
struct MixBlock<'a> {
    of: Operands<'a>,
    at: &'a Slots,
    j0: usize,
    cols: usize,
    kernels: &'a [StreamKernels],
    out: &'a DramTensor,
}

impl MixBlock<'_> {
    /// The block's tile rows `rows` at the end of `job`.
    fn push(&self, job: &mut Job, rows: std::ops::Range<usize>) {
        let (Operands { m_low, xn, .. }, at) = (self.of, self.at);
        let [ht, rt] = self.of.tiles();
        job.push(Step::List {
            what: "hc_rm load w_up",
            entries: self.read_w(),
        });
        let sems = at.accumulate;
        let init = [(sems.unpacked, 0), (sems.computed, 0), (sems.free, 1)];
        let init = init.map(|(sem, n)| (sem, n, 15)).to_vec();
        const PRODUCT: ListNames = ListNames {
            reads: "hc_rm mm l1",
            writes: "hc_rm mm out",
        };
        const ACCUMULATE: ListNames = ListNames {
            reads: "hc_rm load xn",
            writes: "hc_rm write mixed",
        };
        for tr in rows {
            job.push(Step::List {
                what: "hc_rm load m_low",
                entries: read_run(m_low, tr * m_low.grid()[1], rt, at.m),
            });
            for (s, stream) in self.kernels.iter().enumerate() {
                let (programs, mop) = &stream.product;
                let product = Step::Kernel {
                    programs: programs.clone(),
                    init: vec![(at.product.ready, 0, 15), (at.product.free, 1, 15)],
                    mop: Box::new(*mop),
                    half: None,
                };
                push_block(job, PRODUCT, Vec::new(), [product].into_iter(), Vec::new());

                let first = tr * xn.grid()[1] + s * ht + self.j0;
                let reads = read_run(xn, first, self.cols, at.xn);
                let writes = match s + 1 == self.kernels.len() {
                    true => write_tiles(self.out, tr, self.j0, self.cols, at.acc),
                    false => Vec::new(),
                };
                let accumulate = Step::kernel(stream.accumulate.clone(), init.clone(), None);
                push_block(job, ACCUMULATE, reads, [accumulate].into_iter(), writes);
            }
        }
    }

    /// Every stream's `W_up` in the block's columns, read once a job.
    fn read_w(&self) -> Vec<Entry> {
        let Operands { m_low, w_up, .. } = self.of;
        let ht = self.of.tiles()[0];
        let a = unread_row(m_low, m_low.cols);
        let streams = self.kernels.iter().enumerate();
        streams
            .flat_map(|(s, k)| gather_of_block(&k.block, s * ht + self.j0, a, w_up))
            .collect()
    }
}
