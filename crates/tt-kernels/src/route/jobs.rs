//! The jobs of a route table's own kernels ([`crate::sfpu::route`]): what each tile row of tokens reads and writes.
//!
//! An expert table (`[n, w]`, a row a tile row of tokens, or one row) lies in a matrix's tiles, and in a kernel's
//! slot one expert after another ([`TableRow`]): the same rows of sixteen, moved one by one.

use std::sync::Arc;

use tt_isa::backend::Gpr;
use tt_isa::dm::{fill, words, TILE_SLOT};
use tt_isa::l1::SLOT_DATA;

use super::RouteShape;
use crate::code::Programs;
use crate::graph::OpDesc;
use crate::job::{read_face_row, read_tile, write_face_row, write_run, Entry};
use crate::memo::KeptPrograms;
use crate::runtime::SemaphoreInit;
use crate::sfpu::kernel::SfpuSemaphores;
use crate::sfpu::route::{self, rows, NO_PICK};
use crate::sfpu_roles::SfpuRoles;
use crate::tensor::{DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError, Work};

/// The unpacker's and the packer's base, each set for the tile at hand.
const AT_GPR: Gpr = Gpr::R32;

/// One of the three kernels, and what its programs hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kernel {
    Count { k: usize, experts: usize },
    Starts { experts: usize },
    Slots { k: usize, experts: usize, none: u32 },
    Shared { none: u32 },
}

/// A kernel's tiles in L1 and its programs.
struct Built {
    /// A slot a tile it reads, and one a tile it makes, in [`Kernel::tiles`]' order.
    reads: Vec<u32>,
    makes: Vec<u32>,
    init: Vec<SemaphoreInit>,
    programs: Programs,
}

impl Kernel {
    /// Where in `Dst` the tiles lie that it reads, and those it makes.
    fn tiles(self) -> (&'static [u32], &'static [u32]) {
        match self {
            Kernel::Count { .. } => (&[rows::PICKS], &[rows::COUNTS]),
            Kernel::Starts { .. } => (&[rows::TOTALS], &[rows::ENDS, rows::STARTS]),
            Kernel::Slots { .. } => (&[rows::PICKS, rows::FIRST, rows::BEFORE], &[rows::PICKS]),
            Kernel::Shared { .. } => (&[rows::PAGE, rows::PAGE_BEFORE], &[rows::SHARED]),
        }
    }

    fn built(self) -> Result<Arc<Built>> {
        static KEPT: KeptPrograms<Kernel, Arc<Built>> = KeptPrograms::new("route programs");
        KEPT.get_or_try_build(self, (), |keep, &kernel, ()| {
            let (reads, makes) = kernel.tiles();
            let mut req = crate::l1::Requirements::new(1);
            let mut slots = |name, n: usize| -> Vec<_> {
                let align = tt_isa::dram::ALIGN;
                (0..n)
                    .map(|_| req.scratch(name, TILE_SLOT, align, 0..1))
                    .collect()
            };
            let read_at = slots("route operand", reads.len());
            let made_at = slots("route result", makes.len());
            let unpacked = req.semaphore("route unpacked", 0, 0..1);
            let free = req.semaphore("route Dst free", 1, 0..1);
            let computed = req.semaphore("route computed", 0, 0..1);
            let plan = req
                .plan(crate::l1::arena())
                .map_err(|e| TensorError::Shape(e.to_string()))?;
            let at =
                |slots: Vec<_>| -> Vec<u32> { slots.into_iter().map(|s| plan.addr(s)).collect() };
            let (read_at, made_at) = (at(read_at), at(made_at));
            let sems = SfpuSemaphores {
                unpacked: plan.semaphore(unpacked),
                computed: plan.semaphore(computed),
                free: plan.semaphore(free),
            };
            let code = match kernel {
                Kernel::Count { k, experts } => route::count(k, experts),
                Kernel::Starts { experts } => route::starts(experts),
                Kernel::Slots { k, experts, none } => route::slots(k, experts, none),
                Kernel::Shared { none } => route::shared(none),
            };
            let mut roles = SfpuRoles::new(read_at[0], sems);
            roles.unpacks(None, |unpack| {
                for (&slot, &row) in read_at.iter().zip(reads) {
                    unpack.unpack_tile(AT_GPR, slot, row);
                }
            });
            roles.computes(None, |math| math.code(&code));
            roles.packs(None, |pack| {
                for (&slot, &row) in made_at.iter().zip(makes) {
                    pack.pack_tile(AT_GPR, slot, row);
                }
            });
            let roles = roles.finish("route").map_err(TensorError::Shape)?;
            Ok(Arc::new(Built {
                reads: read_at,
                makes: made_at,
                init: vec![
                    (sems.unpacked, 0, 15),
                    (sems.computed, 0, 15),
                    (sems.free, 1, 15),
                ],
                programs: keep.programs(roles),
            }))
        })
    }
}

impl Built {
    /// The job between the list that fills its slots and the one that writes them out.
    fn job(&self, reads: Vec<Entry>, writes: Vec<Entry>) -> Job {
        vec![
            Step::list("route gather", reads),
            Step::kernel(self.programs.clone(), self.init.clone(), None),
            Step::list("route write", writes),
        ]
    }
}

/// Row `row` of an expert table.
#[derive(Clone, Copy)]
struct TableRow<'a> {
    table: &'a DramTensor,
    row: usize,
}

impl TableRow<'_> {
    /// Its sixteens in turn, `entry` of each: the tile, the row and the half it is there, and where it lies in the slot
    /// at `slot`.
    fn each(
        self,
        slot: u32,
        entry: impl Fn(tt_isa::dram::DramRange, [usize; 2], u32) -> Entry,
    ) -> Vec<Entry> {
        (0..self.table.cols / 16)
            .map(|s| {
                let tile = self.table.tile(self.row / 32, s / 2);
                let at = slot + SLOT_DATA + 64 * s as u32;
                entry(tile, [self.row % 32, s % 2], at)
            })
            .collect()
    }

    fn read(self, slot: u32) -> Vec<Entry> {
        self.each(slot, |tile, place, at| {
            read_face_row(tile, place, place[1], at)
        })
    }

    fn write(self, slot: u32) -> Vec<Entry> {
        self.each(slot, |tile, place, at| write_face_row(at, tile, place))
    }
}

/// Tile row `r` of the picks to the slot at `slot`, [`NO_PICK`] wherever there is none.
fn read_picks(ids: &DramTensor, r: usize, slot: u32) -> Vec<Entry> {
    let tokens = (ids.rows - 32 * r).min(32) as u32;
    let none = words::Fill {
        op: words::FillOp::Words,
        value: NO_PICK,
        valid: fill::param(tokens, ids.cols as u32),
        dst: slot,
    };
    // The fill writes over the tile once it has landed.
    vec![
        read_tile(ids.tile(r, 0), slot, r),
        words::Wait::MOVES.encode(),
        none.encode(),
    ]
}

/// A slot of zeros.
fn zeros(slot: u32) -> Vec<Entry> {
    let data = slot + SLOT_DATA;
    // A fill leaves a datum at least: the one beside it copied there.
    let fill = words::Fill {
        op: words::FillOp::Words,
        value: 0,
        valid: fill::param(1, 1),
        dst: slot,
    };
    let first = words::L1Copy {
        op: words::CopyOp::Words,
        src: data + 4,
        dst: data,
        count: 1,
        src_stride: 4,
        dst_stride: 4,
        reps: 0,
        steps: words::RepSteps::NONE,
    };
    vec![fill.encode(), first.encode()]
}

/// Each tile row's picks of every expert: I32 `[tile rows, w]`, the columns past the experts 0.
pub(crate) fn counts(alloc: &mut DramAlloc, ids: &DramTensor, shape: RouteShape) -> Result<Work> {
    let kernel = Kernel::Count {
        k: shape.k,
        experts: shape.experts,
    }
    .built()?;
    let out = DramTensor::alloc_elem(alloc, ids.grid()[0], shape.width(), Elem::I32)?;
    let jobs = (0..out.rows)
        .map(|row| {
            let table = TableRow { table: &out, row };
            let reads = read_picks(ids, row, kernel.reads[0]);
            kernel.job(reads, table.write(kernel.makes[0]))
        })
        .collect();
    let desc = OpDesc::new("route counts", [ids], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Where the experts' pages lie, both I32 `[1, w]`.
pub(crate) struct Starts {
    /// The page past each expert's last.
    pub(crate) ends: DramTensor,
    /// Each expert's first slot, plus one.
    pub(crate) first: DramTensor,
}

/// The experts' pages, from the last row of `picked` ([`counts`]' sums down the tile rows): one job.
pub(crate) fn starts(
    alloc: &mut DramAlloc,
    picked: &DramTensor,
    shape: RouteShape,
) -> Result<(Starts, Vec<Job>, OpDesc)> {
    let kernel = Kernel::Starts {
        experts: shape.experts,
    }
    .built()?;
    let mut table = || DramTensor::alloc_elem(alloc, 1, shape.width(), Elem::I32);
    let (ends, first) = (table()?, table()?);
    let totals = TableRow {
        table: picked,
        row: picked.rows - 1,
    };
    let writes = [&ends, &first]
        .into_iter()
        .zip(&kernel.makes)
        .flat_map(|(table, &slot)| TableRow { table, row: 0 }.write(slot))
        .collect();
    let jobs = vec![kernel.job(totals.read(kernel.reads[0]), writes)];
    let desc = OpDesc::new("route starts", [picked], [&ends, &first]);
    Ok((Starts { ends, first }, jobs, desc))
}

/// Which pages of `page_ids` (`[P, 1]`) share the weights of the page before them, groups of `group` pages apart:
/// I32 `[P, 2]`, the expert whose weights page `p` reads, `none` where the page before has the same, and 1
/// where it has nothing to copy. A page of `none` reads and copies nothing.
pub(crate) fn shared_pages(
    alloc: &mut DramAlloc,
    page_ids: &DramTensor,
    none: u32,
    group: usize,
) -> Result<Work> {
    assert!(
        group > 1 && 16 % group == 0,
        "groups of {group} across faces"
    );
    let kernel = Kernel::Shared { none }.built()?;
    let out = DramTensor::alloc_elem(alloc, page_ids.rows, 2, Elem::I32)?;
    let to = out.tensor_ref();
    let &[pages, before] = &kernel.reads[..] else {
        unreachable!("two tiles");
    };
    // Each page's expert one row down, but none into a group's first: those keep what no expert is.
    const ROW: u32 = 16 * 4;
    const FACES_BELOW: u16 = 2 * 256 * 4;
    let data = before + SLOT_DATA;
    let fill = words::Fill {
        op: words::FillOp::Words,
        value: NO_PICK,
        valid: fill::param(1, 1),
        dst: before,
    };
    let copy = |src: u32, dst: u32, count: usize, stride: u32, reps: u32, steps| {
        words::L1Copy {
            op: words::CopyOp::Words,
            src,
            dst,
            count: count as u32,
            src_stride: stride,
            dst_stride: stride,
            reps,
            steps,
        }
        .encode()
    };
    let jobs = (0..out.grid()[0])
        .map(|r| {
            let mut reads = vec![
                read_tile(page_ids.tile(r, 0), pages, r),
                fill.encode(),
                // The datum a fill leaves, from the one beside it.
                copy(data + 4, data, 1, 4, 0, words::RepSteps::NONE),
            ];
            let both = words::RepSteps {
                src: FACES_BELOW,
                dst: FACES_BELOW,
            };
            reads.extend((1..group as u32).map(|i| {
                let (src, dst) = (pages + SLOT_DATA + (i - 1) * ROW, data + i * ROW);
                copy(src, dst, 16 / group, group as u32 * ROW, 2, both)
            }));
            let writes = write_run(kernel.makes[0], &to, r..r + 1).to_vec();
            kernel.job(reads, writes)
        })
        .collect();
    let desc = OpDesc::new("shared pages", [page_ids], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Each pick's slot: I32 `[t, k]`, [`RouteShape::sentinel`] for a pick not on the card.
pub(crate) fn slots(
    alloc: &mut DramAlloc,
    ids: &DramTensor,
    first: &DramTensor,
    picked: &DramTensor,
    shape: RouteShape,
) -> Result<Work> {
    let kernel = Kernel::Slots {
        k: shape.k,
        experts: shape.experts,
        none: shape.sentinel() as u32,
    }
    .built()?;
    let out = DramTensor::alloc_elem(alloc, ids.rows, ids.cols, Elem::I32)?;
    let to = out.tensor_ref();
    let jobs = (0..out.grid()[0])
        .map(|r| {
            let [picks, firsts, before] = kernel.reads[..] else {
                unreachable!("three tiles");
            };
            let mut reads = read_picks(ids, r, picks);
            let row = TableRow {
                table: first,
                row: 0,
            };
            reads.extend(row.read(firsts));
            reads.extend(match r.checked_sub(1) {
                Some(row) => TableRow { table: picked, row }.read(before),
                None => zeros(before),
            });
            let writes = write_run(kernel.makes[0], &to, r..r + 1).to_vec();
            kernel.job(reads, writes)
        })
        .collect();
    let desc = OpDesc::new("route slots", [ids, first, picked], [&out]);
    Ok(Work { out, jobs, desc })
}
