//! An op that is a round of sums and nothing else: what a round costs, and the bits it makes.

use std::ops::Range;
use std::sync::Arc;

use tt_isa::dm::TILE_SLOT;

use super::{copy_programs, Crew, SumSlots};
use crate::between_units::At;
use crate::code::Programs;
use crate::job::{push_chunk, read_run, slot, write_run, Entry, ListNames};
use crate::l1::{Placed, Requirements};
use crate::runtime::SemaphoreInit;
use crate::sandwich::HALF_ROWS;
use crate::sfpu::reduce::{self, ReduceSemaphores};
use crate::tensor::{DramAlloc, DramTensor, Elem, Job, Result, TensorError, Work};

/// What is made of the parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// Every part's unit writes the sums.
    Sums,
    /// The same in two rounds, the first of so many sums: no part of the others is sent before the
    /// first round's sums have come, as where they are made from them.
    Staged(usize),
    /// Every part's unit writes its own part: the same reads, kernels and writes, and no round.
    Own,
}

struct Place {
    slots: SumSlots,
    parts: u32,
    sent: u32,
    out: u32,
    sems: ReduceSemaphores,
    init: Vec<SemaphoreInit>,
}

fn place(parts: usize, sums: usize) -> Result<Place> {
    let mut req = Requirements::new(1);
    for (name, slots) in [
        ("meter parts", sums),
        ("meter sent", sums),
        ("meter sums", sums),
        ("meter out", sums),
        ("meter arrived", parts.div_ceil(2)),
        ("meter made", 1),
        ("meter gathered", sums),
    ] {
        req.scratch(name, slots as u64 * TILE_SLOT, tt_isa::dram::ALIGN, 0..1);
    }
    for (name, start) in [
        ("meter unpacked", 0),
        ("meter consumed", 1),
        ("meter computed", 0),
        ("meter packed", 1),
    ] {
        req.semaphore(name, start, 0..1);
    }
    let req = Arc::new(req);
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(format!("a round of sums: {e}")))?;
    let l1 = Placed::new(req, plan, 0);
    Ok(Place {
        slots: SumSlots {
            arrived: l1.addr("meter arrived"),
            made: l1.addr("meter made"),
            gathered: l1.addr("meter gathered"),
            sums: l1.addr("meter sums"),
        },
        parts: l1.addr("meter parts"),
        sent: l1.addr("meter sent"),
        out: l1.addr("meter out"),
        sems: ReduceSemaphores {
            unpacked: l1.semaphore("meter unpacked"),
            consumed: l1.semaphore("meter consumed"),
            computed: l1.semaphore("meter computed"),
            packed: l1.semaphore("meter packed"),
        },
        init: l1.semaphore_init(),
    })
}

const NAMES: ListNames = ListNames {
    reads: "sums gather",
    writes: "sums scatter",
};

/// `parts` (`[rows, parts sums 32]`, F32, [`HALF_ROWS`] rows at most) a run of `sums` tiles a part, and
/// of each run's tile `i` the sum over the parts, written in every part's place.
pub(crate) fn round(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    sums: usize,
    tiles: &[At],
    what: Round,
) -> Result<(Work, usize)> {
    x.expect("parts to sum", Elem::F32)?;
    let refused = |why: &str| TensorError::Shape(format!("a round of sums: {why}"));
    let parts = x.grid()[1] / sums.max(1);
    let sound = sums > 0 && parts > 1 && x.cols == 32 * parts * sums;
    if !sound || x.rows > HALF_ROWS as usize {
        return Err(refused("its parts' shape"));
    }
    let rounds: Vec<Range<usize>> = match what {
        Round::Own => Vec::new(),
        Round::Sums => std::iter::once(0..sums).collect(),
        Round::Staged(first) if (1..sums).contains(&first) => {
            vec![0..first, first..sums]
        }
        Round::Staged(_) => return Err(refused("a round without a sum")),
    };
    let crew = Crew::of(tiles, parts, sums).ok_or_else(|| refused("too few units"))?;
    let at = place(parts, sums)?;
    let rows = x.rows as u32;
    let layout = |outputs, per, in_at, out_at| reduce::Layout {
        outputs,
        per,
        in_at,
        out_at,
        sems: at.sems,
        init: at.init.clone(),
    };
    let copy = |tiles, from, to| copy_programs(rows, &layout(tiles, 1, from, to));
    let out = DramTensor::alloc_elem(alloc, x.rows, x.cols, Elem::F32)?;
    let chunk = |job: &mut Job, reads: Vec<Entry>, programs: Programs, writes: Vec<Entry>| {
        push_chunk(job, NAMES, reads, (programs, &at.init), writes);
    };
    let own = |p: usize, sums_of: &Range<usize>| {
        let run = p * sums + sums_of.start..p * sums + sums_of.end;
        let to = slot(at.parts, sums_of.start);
        read_run(&x.tensor_ref(), run, x.grid()[1], to).to_vec()
    };
    let mut jobs: Vec<Job> = Vec::with_capacity(crew.units());
    for p in 0..parts {
        let (mut job, mut reads) = (Job::new(), Vec::new());
        let mut writes = write_run(at.out, &out.tensor_ref(), p * sums..(p + 1) * sums).to_vec();
        if rounds.is_empty() {
            let kept = copy(sums, at.parts, at.sent);
            chunk(&mut job, own(p, &(0..sums)), kept, Vec::new());
            chunk(&mut job, reads, copy(sums, at.sent, at.out), writes);
            jobs.push(job);
            continue;
        }
        for (round, of) in (0u32..).zip(&rounds) {
            let [from, sent] = [at.parts, at.sent].map(|at| slot(at, of.start));
            reads.extend(own(p, of));
            let send = crew.send(p, of, sent, &at.slots);
            let reads = std::mem::replace(&mut reads, vec![Crew::ready(round)]);
            chunk(&mut job, reads, copy(of.len(), from, sent), send);
        }
        writes.extend(crew.part_done(p, rounds.len() as u32));
        chunk(&mut job, reads, copy(sums, at.slots.sums, at.out), writes);
        jobs.push(job);
    }
    if !rounds.is_empty() {
        for hub in 0..sums {
            let mut job = Job::new();
            let mut reads = Crew::starts().to_vec();
            reads.push(crew.arrived());
            let mut writes = crew.hub_open().to_vec();
            writes.extend(crew.hand_in(hub, &at.slots));
            let tiles = parts.div_ceil(2);
            let of = layout(1, tiles, at.slots.arrived, at.slots.made);
            chunk(
                &mut job,
                reads,
                super::sum_programs(parts, rows, &of),
                writes,
            );
            jobs.push(job);
        }
        let mut job = Job::new();
        let mut writes = crew.root_open();
        for of in &rounds {
            writes.extend(crew.hand_out(of, &at.slots));
        }
        writes.extend(crew.root_done(sums, rounds.len() as u32));
        // A kernel whose result nobody reads: every chunk has one.
        let idle = copy_programs(1, &layout(1, 1, at.parts, at.sent));
        chunk(&mut job, Crew::starts().to_vec(), idle, writes);
        jobs.push(job);
    }
    let units = jobs.len();
    let desc = crate::graph::OpDesc::new("a round of sums", [x], [&out]);
    Ok((Work { out, jobs, desc }, units))
}
