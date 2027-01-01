//! What a builder returns: an op's jobs and their steps ([`Work`], [`Job`], [`Step`]), and the
//! helpers that deal them out.

use tt_isa::dm::TILE_SLOT;

use super::error::{Result, TensorError};
use super::DramTensor;
use crate::code::Programs;
use crate::matmul::{self, Fidelity, SrcRoute, Staging};

/// One step of a [`Job`], run on one tile.
#[derive(Clone, Debug)]
pub enum Step {
    /// A data-mover list on the tile's RISCV B: entries (`tt_isa::dm::Entry`)
    /// and op records (`tt_isa::dm::record`), which the mover expands. Any
    /// length: the session splits it into lists the mover takes, never inside
    /// a record.
    List {
        /// What it is, for [`stats`](super::stats).
        what: &'static str,
        entries: Vec<[u32; 8]>,
    },
    /// A kernel on the tile's resident roles: its three role programs and their block repeats, run
    /// concurrently, and the semaphores its plan gave it as a run initialises
    /// them (`crate::l1::Plan::semaphore_init`). It must leave every one where
    /// it started (`Kernel::restores_semaphores`), since the mover runs it
    /// back to back with no setup between runs.
    Kernel {
        programs: Programs,
        init: Vec<crate::runtime::SemaphoreInit>,
        /// Each role's MOP Expander configuration (`runtime::Kernel::mop`):
        /// the kernels of one list share it, so a list ends where it changes.
        mop: Box<[Option<tt_isa::frontend::mop::MopConfig>; 3]>,
        /// Which half of a double-buffered pair this kernel's block is staged
        /// in (`matmul::Staging::SlotsHalf`), if it is: the session may then
        /// overlap the moves of a unit's next and last blocks with it
        /// (checklist 9.15). `None` runs it as one `KERNEL`.
        half: Option<u8>,
    },
    /// A standalone transfer through L1: B reads each batch in and NC writes
    /// it out, one credit a batch (`tt_isa::dataflow::Stream::Transfer`).
    /// Consecutive transfers of the same depth on a tile share one shared
    /// packet (`dm::op::PAIR`) with no kernel in it, so B only reads and NC
    /// only writes GDDR.
    Transfer {
        /// What it is, for [`stats`](super::stats).
        what: &'static str,
        /// Batches in flight: 1, the next batch reads only after this one's
        /// writes are acknowledged, or 2, alternating halves of a staging
        /// area. The builder places each batch's slots to match.
        depth: u16,
        batches: Vec<TransferBatch>,
    },
}

impl Step {
    /// The list `what`.
    pub(crate) fn list(what: &'static str, entries: impl Into<Vec<[u32; 8]>>) -> Step {
        let entries = entries.into();
        Step::List { what, entries }
    }

    /// The transfer `what` of one batch: `read` fills the slots that `write` writes out.
    pub(super) fn transfer(
        what: &'static str,
        read: Vec<[u32; 8]>,
        write: impl Into<Vec<[u32; 8]>>,
    ) -> Step {
        let write = write.into();
        Step::Transfer {
            what,
            depth: 1,
            batches: vec![TransferBatch { read, write }],
        }
    }

    /// `programs` as a kernel started from `init`, with no `MOP` configured: one of its own, or staged
    /// in `half` of a double-buffered pair.
    pub(crate) fn kernel(
        programs: Programs,
        init: Vec<crate::runtime::SemaphoreInit>,
        half: Option<u8>,
    ) -> Step {
        Step::Kernel {
            programs,
            init,
            mop: Box::new([None; 3]),
            half,
        }
    }

    /// This kernel, its block staged in `half` ([`Step::Kernel::half`]).
    pub(crate) fn in_half(mut self, to: impl Into<Option<u8>>) -> Step {
        match &mut self {
            Step::Kernel { half, .. } => *half = to.into(),
            Step::List { .. } | Step::Transfer { .. } => {
                panic!("only a kernel is staged in a half")
            }
        }
        self
    }
}

/// One credit of a [`Step::Transfer`]: the entries B runs to fill its slots
/// (reads, and what shapes them: host moves, tilizes, padding fills) and the
/// entries NC runs to write them out (`WRITE` entries and writing records).
/// Each side must stay within [`TRANSFER_SIDE_MAX`] entries, so a batch fits a
/// packet.
#[derive(Clone, Debug)]
pub struct TransferBatch {
    pub read: Vec<[u32; 8]>,
    pub write: Vec<[u32; 8]>,
}

/// Most entries either side of a [`TransferBatch`] may hold: with its two
/// credits, a batch's side stays under half a packet (`tt_isa::dm::LIST_MAX`).
pub const TRANSFER_SIDE_MAX: usize = 240;

/// Steps that must run in order on one tile, from one L1 staging area. The
/// jobs of one op are independent of each other: each reads only GDDR and
/// writes only its own output tiles, so they may run on different tiles, in
/// any order, and give the same bits.
pub type Job = Vec<Step>;

/// What an op leaves to run: its output, already allocated, and its jobs.
pub struct Work {
    pub out: DramTensor,
    pub jobs: Vec<Job>,
    /// What the op is, for the L2 graph ([`crate::graph`]): every op says.
    pub desc: crate::graph::OpDesc,
}

/// `0..len` in contiguous runs: one per unit while there is an item for each,
/// more if a run would exceed `max` items, and as even as integer division
/// allows (no two runs differ by more than one item).
pub fn runs(len: usize, units: usize, max: usize) -> Vec<std::ops::Range<usize>> {
    let parts = units.max(1).min(len).max(len.div_ceil(max.max(1)));
    (0..parts)
        .map(|p| p * len / parts..(p + 1) * len / parts)
        .collect()
}

/// The rows (or columns) that the last tile of `len` of them holds.
pub(super) fn last_tile(len: usize) -> u32 {
    match len % 32 {
        0 => 32,
        n => n as u32,
    }
}

/// `[mc, nc]` output tiles per block, shrunk from the one-tile plan's until
/// there are at least `units` blocks or no output tile is left to split.
/// Shrinking only ever makes a block smaller, so it still fits wherever the
/// plan's did, and `K` is never touched: each output tile is the same
/// accumulation, in the same order, whichever block it falls in.
pub fn blocks([mt, nt]: [usize; 2], [mc, nc]: [usize; 2], units: usize) -> [usize; 2] {
    let (mut pm, mut pn) = (mt.div_ceil(mc), nt.div_ceil(nc));
    let (mut mc, mut nc) = (mc, nc);
    while mt.div_ceil(mc) * nt.div_ceil(nc) < units && (mc > 1 || nc > 1) {
        // Split the wider side of the block, so blocks stay square-ish and
        // each tile's gather reuses as much of its operands as it can.
        if nc >= mc && nc > 1 {
            pn += 1;
            nc = nt.div_ceil(pn);
        } else {
            pm += 1;
            mc = mt.div_ceil(pm);
        }
    }
    [mc, nc]
}

/// Whether a GDDR matmul gains by pipelining (`Staging::SlotsHalf`): `K`
/// still whole in half the arena, at least two blocks a unit to overlap, and
/// no more than twice the operand tiles gathered. Half-arena blocks are
/// smaller, so each output block re-gathers its operands more often; past
/// twice, card 0 found the gathers outweigh the overlap (1024^3 on 8 tiles:
/// 1x2-tile blocks, x2.18 the tiles, 1.3x slower), and below two blocks a
/// unit there is nothing to overlap.
pub fn pipelining_pays(
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> bool {
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    // What each staging's plan needs of the arena: noted below only where both answers decide.
    let floors = std::cell::Cell::new(0);
    // Tiles gathered over the whole op, and blocks, for a staging.
    let gathered = |st: Staging| -> Option<(usize, usize)> {
        let (s, floor) = matmul::plan_floor([m, k, n], route, fidelity, st);
        let s = s?;
        if s.tiles[1] < kt {
            return None;
        }
        floors.set(floors.get().max(floor));
        let [mc, nc] = blocks([mt, nt], [s.tiles[0], s.tiles[2]], units);
        let (mut tiles, mut count) = (0, 0);
        for i0 in (0..mt).step_by(mc) {
            for j0 in (0..nt).step_by(nc) {
                tiles += (mc.min(mt - i0) + nc.min(nt - j0)) * kt;
                count += 1;
            }
        }
        Some((tiles, count))
    };
    let (Some((full, _)), Some((half, count))) =
        (gathered(Staging::Slots), gathered(Staging::SlotsHalf))
    else {
        // A staging that cannot hold `K` whole cannot in a smaller arena either: no smaller arena
        // changes the answer.
        return false;
    };
    // Both plans decide; a smaller arena that narrowed either could change the answer
    // (`docs/guide/l1-residency.md`).
    crate::l1::note_planned(crate::l1::Planned {
        top: 0,
        need: floors.get(),
    });
    count >= 2 * units.max(1) && half <= 2 * full
}

/// `want` staging slots, or as many as the arena holds ([`crate::l1::arena`]) where fewer: an even
/// number, at least two, so batches can alternate halves.
pub(super) fn arena_group(want: usize) -> usize {
    let slots = (crate::l1::arena().len() / TILE_SLOT) as usize;
    want.min(slots / 2 * 2).max(2)
}

/// `slots` tile slots of scratch for the mover's own use, planned in the data
/// arena (`crate::l1`): where an element-wise run or a column sum stages its
/// tiles.
pub(super) fn staging(name: &'static str, slots: usize) -> Result<u32> {
    let [at] = scratch(crate::l1::arena(), [(name, slots)])?;
    Ok(at)
}

/// Where a job has each of `runs` of tile slots, all held for the whole job and planned in `arena`.
pub(super) fn scratch<const N: usize>(
    arena: tt_isa::l1::Region,
    runs: [(&'static str, usize); N],
) -> Result<[u32; N]> {
    let mut req = crate::l1::Requirements::new(1);
    let held = runs.map(|(name, slots)| {
        req.scratch(name, slots as u64 * TILE_SLOT, tt_isa::dram::ALIGN, 0..1)
    });
    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    Ok(held.map(|b| plan.addr(b)))
}

/// A job of several kernels, one after another over tiles that stay in L1.
pub(super) struct Chain(Job);

impl Chain {
    /// After the list `what`, which reads the tiles.
    pub(super) fn after(what: &'static str, entries: Vec<[u32; 8]>) -> Self {
        Chain(vec![Step::list(what, entries)])
    }

    /// `kernel` next, the empty lists before it called `what` ([`Chain::then_between`]).
    pub(super) fn then(&mut self, what: &'static str, kernel: Step) {
        self.then_between([what; 2], kernel);
    }

    /// `kernel` next. A block is a list, a kernel and a list (`execution_groups`), so two empty lists lie
    /// between two kernels: the one that closes a block and the one that opens the next, called
    /// `between`.
    pub(super) fn then_between(&mut self, between: [&'static str; 2], kernel: Step) {
        if self.0.len() > 1 {
            self.0.extend(between.map(|what| Step::list(what, [])));
        }
        self.0.push(kernel);
    }

    /// The job, ended by the list `what`, its kernels started from the same semaphores
    /// ([`share_semaphore_init`]).
    pub(super) fn written_by(mut self, what: &'static str, entries: Vec<[u32; 8]>) -> Job {
        self.0.push(Step::list(what, entries));
        share_semaphore_init(&mut self.0);
        self.0
    }
}

/// One semaphore initialisation for every kernel of `job`, where their plans agree on each
/// semaphore's starting value (the matmul's, SFPU's and reduction's do: theirs number from zero in
/// the same order). A kernel leaves every semaphore as it found it, those it never takes
/// included, so the union is each one's own. Consecutive blocks join one ownership region only
/// with equal initialisations: one region a job, not one a kernel (~3.5 us each). Where two
/// disagree, `job` is left as it is.
pub(crate) fn share_semaphore_init(job: &mut Job) {
    let mut all: Vec<crate::runtime::SemaphoreInit> = Vec::new();
    for step in job.iter() {
        if let Step::Kernel { init, .. } = step {
            for &(sem, value, max) in init {
                match all.iter().find(|(s, _, _)| *s == sem) {
                    Some(&(_, v, m)) if (v, m) != (value, max) => return,
                    Some(_) => {}
                    None => all.push((sem, value, max)),
                }
            }
        }
    }
    all.sort_by_key(|(s, _, _)| s.index());
    for step in job.iter_mut() {
        if let Step::Kernel { init, .. } = step {
            init.clone_from(&all);
        }
    }
}
