//! The mask of an attention whose every query keeps its `k` best-scored blocks of positions
//! (`Session::unselected_positions`): a row of scores a query, a score a block, and how many positions the query
//! sees. Three ops, the first the scores' rows laid in lines ([`crate::index::DenseRows`]):
//!
//! 1. [`choose()`]: a job a row, its choice ([`crate::sfpu::choose`]) written as a bit a block, 32 to a word.
//! 2. [`expand()`]: the bits on their blocks' positions, with every position the query does not see
//!    ([`crate::sfpu::expand`]). A word is its block's tiles of the mask, so the mask is written as it is made and
//!    read nowhere before the attention.

use tt_isa::backend::{Before, Gpr};
use tt_isa::dm::{fill, words as fill_words, TILE_SLOT};
use tt_isa::l1::SLOT_DATA;
use tt_isa::sync::{self, Semaphore, Unit};

use crate::code::Programs;
use crate::graph::OpDesc;
use crate::index::DenseRows;
use crate::job::{read_face_row, read_run, read_tile, slot, write_face_row, write_run};
use crate::memo::KeptPrograms;
use crate::runtime::SemaphoreInit;
use crate::sfpu::expand::{self, rows};
use crate::sfpu::kernel::SfpuSemaphores;
use crate::sfpu::{choose, choose::MAX_TILES};
use crate::sfpu_roles::SfpuRoles;
use crate::tensor::{runs, DramAlloc, DramTensor, Elem, Job, Pad, Result, Step, TensorError, Work};

/// What a mask is asked for: of each row the `k` best of its scores, each of `block` positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Choice {
    pub k: usize,
    pub block: usize,
}

impl Choice {
    /// Whether rows of `cols` scores are ones it can be made of: whole tiles of them, as many as a job holds.
    pub fn takes(self, cols: usize) -> bool {
        cols > 0
            && cols % 32 == 0
            && choose::tiles(cols) <= MAX_TILES
            && (1..2048).contains(&self.k)
            && expand::BLOCKS.contains(&self.block)
    }

    /// Whether each of `cols` blocks of a row whose first `visible` positions count is masked, and each position past
    /// the row's.
    pub fn reference(self, row: &[f32], visible: usize) -> Vec<bool> {
        let left_out = choose::reference(row, visible / self.block, self.k);
        expand::reference(&left_out, visible, self.block)
    }

    fn check(self, scores: &DenseRows, visible: &DramTensor) -> Result<()> {
        visible.expect("a mask's visible positions", Elem::I32)?;
        if !self.takes(scores.cols) || [visible.rows, visible.cols] != [scores.rows, 1] {
            return Err(TensorError::Shape(format!(
                "the {} best of [{}, {}] scores of {:?} positions, [{}, {}] visible",
                self.k, scores.rows, scores.cols, self.block, visible.rows, visible.cols
            )));
        }
        Ok(())
    }
}

/// What each row of `scores` leaves out, I32 `[rows, cols / 32]`: bit `c % 32` of word `c / 32` is set where block
/// `c` is one of the row's whole visible ones and not among its `k` best, of equals the earliest.
pub(crate) fn choose(
    alloc: &mut DramAlloc,
    scores: &DenseRows,
    visible: &DramTensor,
    choice: Choice,
) -> Result<Work> {
    choice.check(scores, visible)?;
    let (rows, cols) = (scores.rows, scores.cols);
    let (n, shift) = (choose::tiles(cols), choice.block.ilog2());
    let layout = choose::plan_layout_in(n, crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    static KEPT: KeptPrograms<(usize, usize, u32), Programs> =
        KeptPrograms::new("choice words programs");
    let programs = KEPT.get_or_build(
        (cols, choice.k, shift),
        &layout,
        |keep, &(cols, k, shift), layout| keep.programs(choose::roles(layout, cols, k, shift)),
    );
    let out = DramTensor::alloc_elem(alloc, rows, cols / 32, Elem::I32)?;
    out.set_pad(Pad::Undefined);
    let from = scores.slots().tensor_ref();
    let jobs = (0..rows)
        .map(|r| {
            let mut gather = read_run(&from, r * n..(r + 1) * n, n, layout.in_at).to_vec();
            gather.push(read_face_row(
                visible.tile(r / 32, 0),
                [r % 32, 0],
                r,
                layout.limit_at + SLOT_DATA,
            ));
            // Sixteen words a row of `Dst`, every fourth one.
            let scatter: Vec<_> = (0..out.cols.div_ceil(16))
                .map(|g| {
                    let made = layout.out_at + SLOT_DATA + 256 * g as u32;
                    write_face_row(made, out.tile(r / 32, g / 2), [r % 32, g % 2])
                })
                .collect();
            vec![
                Step::list("choice gather", gather),
                Step::kernel(programs.clone(), layout.init.clone(), None),
                Step::list("choice write", scatter),
            ]
        })
        .collect();
    let desc = OpDesc::new("choice words", [scores.slots(), visible], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Words a kernel of [`expand()`] takes.
const WORDS: usize = 4;

/// The unpacker's and the packer's base, each set for the tile at hand.
const AT_GPR: Gpr = Gpr::R32;

/// One of the two places in L1 an expansion's kernels take in turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Half {
    words: u32,
    counts: u32,
    first: u32,
    mask: u32,
}

/// An expansion's L1.
struct ExpandPlan {
    halves: [Half; 2],
    sems: ExpandSemaphores,
    init: Vec<SemaphoreInit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ExpandSemaphores {
    /// The operands are in `Dst`, a word's tiles are, the kernel is done with `Dst`.
    unpacked: Semaphore,
    computed: Semaphore,
    free: Semaphore,
    /// A word's tiles are packed, and another's may take their place.
    packed: Semaphore,
}

fn expand_plan(block: usize) -> Result<ExpandPlan> {
    let mut req = crate::l1::Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    let halves = [0, 1].map(|_| {
        [1, 1, 1, WORDS * block]
            .map(|tiles| req.scratch("mask tiles", tiles as u64 * TILE_SLOT, align, 0..1))
    });
    let [unpacked, computed, free, packed] = [
        ("mask unpacked", 0),
        ("mask computed", 0),
        ("mask Dst free", 1),
        ("mask packed", 0),
    ]
    .map(|(name, first)| req.semaphore(name, first, 0..1));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    Ok(ExpandPlan {
        halves: halves.map(|bufs| {
            let [words, counts, first, mask] = bufs.map(|b| plan.addr(b));
            Half {
                words,
                counts,
                first,
                mask,
            }
        }),
        sems: ExpandSemaphores {
            unpacked: plan.semaphore(unpacked),
            computed: plan.semaphore(computed),
            free: plan.semaphore(free),
            packed: plan.semaphore(packed),
        },
        init: plan.semaphore_init(),
    })
}

/// One kernel's shape: `words` words from column `col` of their tile, `block` positions a bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Piece {
    block: usize,
    col: usize,
    words: usize,
}

impl Piece {
    fn programs(self, half: Half, sems: ExpandSemaphores) -> Result<Programs> {
        type Key = (Piece, Half, ExpandSemaphores);
        static KEPT: KeptPrograms<Key, Programs> = KeptPrograms::new("mask programs");
        KEPT.get_or_try_build((self, half, sems), (), |keep, &(piece, half, sems), ()| {
            Ok(keep.programs(piece.roles(half, sems)?))
        })
    }

    fn roles(self, half: Half, sems: ExpandSemaphores) -> Result<crate::code::LoopedRoles> {
        let ExpandSemaphores {
            unpacked,
            computed,
            free,
            packed,
        } = sems;
        let handed = SfpuSemaphores {
            unpacked,
            computed,
            free,
        };
        let mut roles = SfpuRoles::new(half.words, handed);
        roles.unpacks(None, |unpack| {
            for (at, row) in [
                (half.words, rows::WORDS),
                (half.counts, rows::COUNTS),
                (half.first, rows::FIRST),
            ] {
                unpack.unpack_tile(AT_GPR, at, row);
            }
        });
        for n in 0..self.words {
            let after = if n == 0 { unpacked } else { packed };
            roles.computes_between([after, computed], None, |math| {
                if n == 0 {
                    math.code(&expand::counts(self.block));
                }
                math.code(&expand::word(self.block, self.col + n, n));
            });
            let pack = |pack: &mut crate::sfpu_roles::Role| {
                for t in 0..self.block {
                    let to = slot(half.mask, n * self.block + t);
                    pack.pack_tile(AT_GPR, to, rows::MASK + 64 * t as u32);
                }
            };
            if n + 1 == self.words {
                roles.packs(None, pack);
            } else {
                let role = &mut roles.pack;
                role.extend(sync::take(computed, Before::PACKER));
                pack(role);
                role.extend(sync::post_after(Unit::Packer, packed));
            }
        }
        roles.finish("mask").map_err(TensorError::Shape)
    }
}

/// The Bool `[rows, 32 block words.cols]` mask of `words` ([`choose()`]'s), true at a position whose block's bit is set
/// or that is at or past its row's `visible`. Dealt `units` runs of [`WORDS`] words of 32 rows.
pub(crate) fn expand(
    alloc: &mut DramAlloc,
    words: &DramTensor,
    visible: &DramTensor,
    block: usize,
    units: usize,
) -> Result<Work> {
    words.expect("a mask's words", Elem::I32)?;
    visible.expect("a mask's visible positions", Elem::I32)?;
    let plan = expand_plan(block)?;
    let out = DramTensor::alloc_elem(alloc, words.rows, words.cols * 32 * block, Elem::Bool)?;
    out.set_pad(Pad::Undefined);
    let (to, [rt, ct]) = (out.tensor_ref(), out.grid());
    let across = words.cols.div_ceil(WORDS);
    let pieces = rt * across;
    let mut jobs = Vec::new();
    for run in runs(pieces, units, pieces) {
        let mut job: Job = Vec::new();
        for (b, at) in run.enumerate() {
            let (r, from) = (at / across, at % across * WORDS);
            let (h, half) = (b % 2, plan.halves[b % 2]);
            let piece = Piece {
                block,
                col: from % 32,
                words: WORDS.min(words.cols - from),
            };
            let first = fill_words::Fill {
                op: fill_words::FillOp::Words,
                value: (from * 32 * block) as u32,
                valid: fill::param(1, 1),
                dst: half.first,
            };
            let tiles = r * ct + from * block..r * ct + (from + piece.words) * block;
            job.extend([
                Step::list(
                    "mask gather",
                    vec![
                        read_tile(words.tile(r, from / 32), half.words, b),
                        read_tile(visible.tile(r, 0), half.counts, b),
                        first.encode(),
                    ],
                ),
                Step::kernel(
                    piece.programs(half, plan.sems)?,
                    plan.init.clone(),
                    Some(h as u8),
                ),
                Step::list("mask write", write_run(half.mask, &to, tiles).to_vec()),
            ]);
        }
        jobs.push(job);
    }
    let desc = OpDesc::new("mask of words", [words, visible], [&out]);
    Ok(Work { out, jobs, desc })
}
