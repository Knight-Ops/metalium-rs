//! What a compiled program must be before any of it is sent: entries its tiles may run, moves within
//! what it declares, multicasts that cannot jam each other, and credits that come out even.

use std::collections::HashMap;

use tt_isa::dm::{record, Entry as Decoded, LoopBlock, Mover, MoverError, CREDITS, CREDITS_END};
use tt_isa::l1::Region;
use tt_isa::noc::{multicast::Tree, niu::Niu};

use super::{flow, CompiledError, CompiledProgram};
use crate::between_units::{At, Rect};
use crate::job::{records, Entry};
use crate::tensor::{Job, Step};

/// What a program is checked against.
pub(crate) struct Card<'a> {
    /// The session's units in their order: tiles this chip has, as its own ARC lists them.
    pub(crate) tiles: &'a [At],
    /// The GDDR channels in use, a bit each.
    pub(crate) channels: u32,
    /// The L1 a job may name.
    pub(crate) arena: Region,
}

pub(super) fn check(program: &CompiledProgram, card: &Card<'_>) -> Result<(), CompiledError> {
    let (jobs, tiles) = (&program.work.jobs, &program.tiles);
    // Every other check takes a job's place in the list for its tile.
    if jobs.len() != tiles.len() || card.tiles.get(..tiles.len()) != Some(tiles) {
        return Err(CompiledError::OtherTiles { units: jobs.len() });
    }
    program.l1.check(card.arena).map_err(CompiledError::Plan)?;
    let mut trees = Vec::new();
    for (job, &tile) in jobs.iter().zip(tiles) {
        let mut unit = Unit {
            tile,
            tiles,
            card,
            rects: Vec::new(),
        };
        for (mover, entries) in sections(job) {
            unit.section(mover, entries)?;
        }
        let tree = |&(start, end): &Rect| Tree::new(tile, start, end, Niu::Noc1);
        trees.push((tile, unit.rects.iter().map(tree).collect::<Vec<_>>()));
    }
    uncrossed(&trees)?;
    if let Some((writes, channel, from, to)) =
        crate::barriers::undeclared_move(jobs, &program.work.desc, tiles)
    {
        return Err(CompiledError::Undeclared {
            writes,
            channel,
            from,
            to,
        });
    }
    flow::check(jobs, tiles)
}

/// A job's entries by the mover that runs them: B what comes before a kernel, NC what comes after.
pub(super) fn sections(job: &Job) -> impl Iterator<Item = (Mover, &[Entry])> {
    let mut before_a_kernel = false;
    job.iter().flat_map(move |step| {
        let (one, two) = match step {
            Step::List { entries, .. } => {
                before_a_kernel = !before_a_kernel;
                let mover = if before_a_kernel { Mover::B } else { Mover::NC };
                (vec![(mover, &entries[..])], Vec::new())
            }
            Step::Kernel { .. } => (Vec::new(), Vec::new()),
            Step::Transfer { batches, .. } => (
                batches.iter().map(|b| (Mover::B, &b.read[..])).collect(),
                batches.iter().map(|b| (Mover::NC, &b.write[..])).collect(),
            ),
        };
        one.into_iter().chain(two)
    })
}

/// No two units' multicasts of one program pass the same router: in flight at once they can lose a flit,
/// and nothing then moves on that NoC (`docs/learnings/silicon-operating-notes.md`, "A multicast that never
/// ends"). A unit's own follow each other.
fn uncrossed(trees: &[(At, Vec<Tree>)]) -> Result<(), CompiledError> {
    let mut passed: HashMap<_, At> = HashMap::new();
    for (tile, own) in trees {
        for router in own.iter().flat_map(Tree::routers) {
            let first = *passed.entry(router).or_insert(*tile);
            if first != *tile {
                return Err(CompiledError::CrossedMulticasts {
                    one: first,
                    other: *tile,
                });
            }
        }
    }
    Ok(())
}

/// One unit's entries being checked.
struct Unit<'a> {
    tile: At,
    tiles: &'a [At],
    card: &'a Card<'a>,
    /// The rectangles it multicasts to.
    rects: Vec<Rect>,
}

impl Unit<'_> {
    fn section(&mut self, mover: Mover, entries: &[Entry]) -> Result<(), CompiledError> {
        let mut at = 0;
        while let Some(rest) = entries.get(at..).filter(|rest| !rest.is_empty()) {
            let head = rest[0];
            if !mover.permits(head[0]) {
                return Err(self.refused(head, MoverError::DIRECTION));
            }
            if head[0] == tt_isa::dm::op::LOOP {
                let block = LoopBlock::decode(rest).map_err(|why| self.refused(head, why))?;
                block.each(|_, body| records(body).try_for_each(|rec| self.record(rec)))?;
                at += block.span();
            } else {
                let len = record::len(head[0]).max(1);
                let rec = rest.get(..len);
                self.record(rec.ok_or_else(|| self.refused(head, MoverError::LENGTH))?)?;
                at += len;
            }
        }
        Ok(())
    }

    /// One entry, or each that a record stands for.
    fn record(&mut self, rec: &[Entry]) -> Result<(), CompiledError> {
        if let [entry] = rec {
            return self.entry(*entry);
        }
        let mut why_not = Ok(());
        let expanded = record::expand(rec, |entry| {
            why_not = self.entry(entry);
            // What it was is in `why_not`: this only stops the expansion.
            why_not.as_ref().map_or(Err(MoverError::OP), |()| Ok(()))
        });
        why_not?;
        expanded.map_err(|why| self.refused(rec[0], why))
    }

    fn entry(&mut self, entry: Entry) -> Result<(), CompiledError> {
        let decoded = Decoded::decode(self.card.channels, entry);
        match decoded.map_err(|why| self.refused(entry, why))? {
            Decoded::Move { descriptor, .. } => {
                self.own(entry, descriptor.l1, descriptor.range.len())
            }
            Decoded::L1Write {
                x,
                y,
                to,
                from,
                len,
            } => {
                self.peer((x, y))?;
                self.own(entry, to, u64::from(len))?;
                self.own(entry, from, u64::from(len))
            }
            Decoded::L1Read {
                x,
                y,
                from,
                to,
                len,
            } => {
                self.peer((x, y))?;
                self.own(entry, from, u64::from(len))?;
                self.own(entry, to, u64::from(len))
            }
            Decoded::L1Multicast {
                start,
                end,
                to,
                from,
                len,
                ..
            } => {
                for y in start.1..=end.1 {
                    for x in start.0..=end.0 {
                        self.peer((x, y))?;
                    }
                }
                if !self.rects.contains(&(start, end)) {
                    self.rects.push((start, end));
                }
                // A credit word's sixteen bytes or the data's: its decode took no others.
                if (CREDITS..CREDITS_END).contains(&u64::from(to)) {
                    return Ok(());
                }
                self.own(entry, to, u64::from(len))?;
                self.own(entry, from, u64::from(len))
            }
            Decoded::Credit { x, y, .. } => self.peer((x, y)),
            Decoded::WaitCredit { .. } | Decoded::Buffer { .. } | Decoded::Wait { .. } => Ok(()),
            // Launches, barriers, calls and pokes are the session's; the rest no generator sends yet.
            _ => Err(self.refused(entry, MoverError::OP)),
        }
    }

    /// `len` bytes at `at` lie where the program's L1 was planned, on this tile or on another alike.
    fn own(&self, entry: Entry, at: u32, len: u64) -> Result<(), CompiledError> {
        match self.card.arena.contains(u64::from(at), len) {
            true => Ok(()),
            false => Err(self.refused(entry, MoverError::RANGE)),
        }
    }

    /// `tile` runs a job of the program.
    fn peer(&self, tile: At) -> Result<(), CompiledError> {
        match self.tiles.contains(&tile) {
            true => Ok(()),
            false => Err(CompiledError::Stranger {
                from: self.tile,
                tile,
            }),
        }
    }

    fn refused(&self, entry: Entry, why: MoverError) -> CompiledError {
        CompiledError::Entry {
            tile: self.tile,
            entry,
            why,
        }
    }
}
