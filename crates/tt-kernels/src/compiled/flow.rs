//! All units' credits run on the host: whether every wait of a program is met, and every credit word is
//! given back at zero.
//!
//! What is run are the lists themselves, not a description of them, cut where the session cuts them
//! (`session::linking`), and in the tightest order a card could fall into: no unit begins a round before every
//! unit has ended the last, and a kernel takes its turn only with its slots free. A wait is for a count to
//! have reached a number, and counts only rise until a unit takes its own back, so what runs to its end here
//! does so in any looser order. The one way round that, a count taken back before its last wait, is looked
//! for by running every program twice, the writers last and the writers first.

use std::collections::HashMap;

use tt_isa::dataflow::Action;
use tt_isa::dm::words::{Buffer, Credit, L1Multicast, WaitCredit};
use tt_isa::dm::{credit_word, op, record, CREDIT_WORDS};

use super::CompiledError;
use crate::between_units::At;
use crate::job::Entry;
use crate::session::linked_groups;
use crate::tensor::{Job, Step};

const WORDS: usize = CREDIT_WORDS as usize;

/// Chunks a unit's kernels are fed, and have written out, ahead of them (`tt_isa::dataflow`).
const DEPTH: u32 = 2;

pub(super) fn check(jobs: &[Job], tiles: &[At]) -> Result<(), CompiledError> {
    let linked = linked_groups(jobs, jobs.len()).map_err(|e| CompiledError::Form(e.to_string()))?;
    let rounds = match linked {
        Some(units) => units,
        // No unit waits on another.
        None => jobs.iter().map(|job| vec![Some(job.clone())]).collect(),
    };
    for writers_first in [false, true] {
        let mut run = Run::new(tiles);
        for round in 0..rounds.iter().map(Vec::len).max().unwrap_or(0) {
            let units: Result<Vec<Actors>, _> = rounds
                .iter()
                .map(|unit| {
                    let steps = unit.get(round).and_then(Option::as_deref);
                    Actors::of(steps.unwrap_or_default())
                })
                .collect();
            run.round(units?, writers_first)?;
        }
        run.cleared()?;
    }
    Ok(())
}

/// What a mover does that another may wait for.
#[derive(Clone, Copy)]
enum Turn {
    /// An entry that counts or waits in the tiles' credit words.
    Counts(Entry),
    /// A turn at one of the unit's own streams.
    Local(Local, Action),
}

/// A unit's own streams.
#[derive(Clone, Copy)]
enum Local {
    Input,
    Output,
    Transfer,
}

/// What a unit's movers and kernels have left of a round.
struct Actors {
    reader: std::vec::IntoIter<Turn>,
    writer: std::vec::IntoIter<Turn>,
    kernels: u32,
    /// How many batches a transfer has in flight.
    depth: u32,
    /// Batches pushed into each of [`Local`] and popped out of it.
    pushed: [u32; 3],
    popped: [u32; 3],
}

impl Actors {
    fn of(steps: &[Step]) -> Result<Self, CompiledError> {
        let (mut reader, mut writer) = (Vec::new(), Vec::new());
        let (mut kernels, mut transfers) = (0, DEPTH);
        let around = |turns: &mut Vec<Turn>, of, first, entries: &[Entry], last| {
            turns.push(Turn::Local(of, first));
            turns.extend(counting(entries));
            turns.push(Turn::Local(of, last));
        };
        let mut rest = steps;
        while let Some((step, after)) = rest.split_first() {
            match (step, after) {
                (
                    Step::List { entries: read, .. },
                    [Step::Kernel { .. }, Step::List { entries: write, .. }, next @ ..],
                ) => {
                    let (input, output) = (Local::Input, Local::Output);
                    around(&mut reader, input, Action::Reserve, read, Action::Push);
                    around(&mut writer, output, Action::Wait, write, Action::Pop);
                    kernels += 1;
                    rest = next;
                }
                (Step::Transfer { depth, batches, .. }, next) => {
                    transfers = u32::from(*depth);
                    for batch in batches {
                        let t = Local::Transfer;
                        around(&mut reader, t, Action::Reserve, &batch.read, Action::Push);
                        around(&mut writer, t, Action::Wait, &batch.write, Action::Pop);
                    }
                    rest = next;
                }
                _ => {
                    let why = "a job is not chunks of a list, a kernel and a list, or transfers";
                    return Err(CompiledError::Form(why.into()));
                }
            }
        }
        Ok(Actors {
            reader: reader.into_iter(),
            writer: writer.into_iter(),
            kernels,
            depth: transfers,
            pushed: [0; 3],
            popped: [0; 3],
        })
    }

    /// Batches in `stream` that its consumer has not taken.
    fn held(&self, stream: Local) -> u32 {
        self.pushed[stream as usize] - self.popped[stream as usize]
    }

    fn room(&self, stream: Local) -> bool {
        let depth = match stream {
            Local::Transfer => self.depth,
            Local::Input | Local::Output => DEPTH,
        };
        self.held(stream) < depth
    }

    /// One kernel more, if its input is there and its output has room.
    fn kernel(&mut self) -> bool {
        let runs = self.kernels > 0 && self.held(Local::Input) > 0 && self.room(Local::Output);
        if runs {
            self.kernels -= 1;
            self.popped[Local::Input as usize] += 1;
            self.pushed[Local::Output as usize] += 1;
        }
        runs
    }
}

/// The turns of a list that another mover may wait for, or that wait.
fn counting(entries: &[Entry]) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut at = 0;
    while let Some(entry) = entries.get(at) {
        match entry[0] {
            op::CREDIT | op::WAIT_CREDIT | op::WRITE_L1_MCAST => turns.push(Turn::Counts(*entry)),
            op::CB => turns.extend(Buffer::of(entry).map(|b| {
                let of = match b.stream {
                    tt_isa::dataflow::Stream::Input => Local::Input,
                    tt_isa::dataflow::Stream::Output => Local::Output,
                    tt_isa::dataflow::Stream::Transfer => Local::Transfer,
                };
                Turn::Local(of, b.action)
            })),
            _ => {}
        }
        // A loop's body is a reader's moves: none of them counts.
        at += record::len(entry[0]).max(1);
    }
    turns
}

/// Which of a tile's credit words lies at `address`.
fn word_at(address: u32) -> Option<usize> {
    (0..CREDIT_WORDS).position(|i| credit_word(i) == address)
}

struct Run<'a> {
    tiles: &'a [At],
    of: HashMap<At, usize>,
    words: Vec<[u32; WORDS]>,
}

impl<'a> Run<'a> {
    fn new(tiles: &'a [At]) -> Self {
        Run {
            tiles,
            of: tiles.iter().enumerate().map(|(u, &t)| (t, u)).collect(),
            words: vec![[0; WORDS]; tiles.len()],
        }
    }

    /// Every unit's share of a round, each actor as far as it goes until all have ended or none can move.
    fn round(&mut self, mut units: Vec<Actors>, writers_first: bool) -> Result<(), CompiledError> {
        loop {
            let mut moved = false;
            for (u, unit) in units.iter_mut().enumerate() {
                for writer in [writers_first, !writers_first] {
                    while self.turn(u, unit, writer) {
                        moved = true;
                    }
                    while unit.kernel() {
                        moved = true;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        let stuck = |(u, unit): (usize, &Actors)| {
            let next = [&unit.reader, &unit.writer].map(|m| m.as_slice().first().copied());
            let wait = next.into_iter().flatten().find_map(|turn| match turn {
                Turn::Counts(entry) => WaitCredit::of(&entry),
                Turn::Local(..) => None,
            });
            (unit.kernels > 0 || next.iter().any(Option::is_some)).then_some((u, wait))
        };
        let stuck: Vec<_> = units.iter().enumerate().filter_map(stuck).collect();
        // A unit that waits on another says more than one that waits on itself.
        let named = stuck.iter().find_map(|&(u, wait)| Some((u, wait?)));
        match (named, stuck.first()) {
            (Some((u, wait)), _) => {
                let word = word_at(wait.addr).unwrap_or_default();
                Err(CompiledError::Stalls {
                    tile: self.tiles[u],
                    word: word as u32,
                    has: self.words[u][word],
                    wants: wait.target,
                })
            }
            (None, Some(&(u, _))) => Err(CompiledError::Form(format!(
                "{:?} waits for ever on a stream of its own",
                self.tiles[u]
            ))),
            (None, None) => Ok(()),
        }
    }

    /// The next turn of unit `u`'s writer or reader, if it can be taken.
    fn turn(&mut self, u: usize, unit: &mut Actors, writer: bool) -> bool {
        let list = if writer { &unit.writer } else { &unit.reader };
        let Some(&next) = list.as_slice().first() else {
            return false;
        };
        let taken = match next {
            Turn::Counts(entry) => self.counts(u, entry),
            Turn::Local(stream, action) => {
                let may = match action {
                    Action::Reserve => unit.room(stream),
                    Action::Wait => unit.held(stream) > 0,
                    _ => true,
                };
                match action {
                    Action::Push => unit.pushed[stream as usize] += 1,
                    Action::Pop => unit.popped[stream as usize] += 1,
                    _ => {}
                }
                may
            }
        };
        if taken {
            let list = if writer {
                &mut unit.writer
            } else {
                &mut unit.reader
            };
            list.next();
        }
        taken
    }

    /// Does what `entry` of unit `u` does to the credit words; `false` for a wait not met.
    fn counts(&mut self, u: usize, entry: Entry) -> bool {
        if let Some(wait) = WaitCredit::of(&entry) {
            let has = word_at(wait.addr).map_or(0, |word| self.words[u][word]);
            return has.wrapping_sub(wait.target) as i32 >= 0;
        }
        if let Some(credit) = Credit::of(&entry) {
            let to = self.of.get(&(credit.x as u8, credit.y as u8));
            if let (Some(&to), Some(word)) = (to, word_at(credit.addr)) {
                let count = &mut self.words[to][word];
                *count = count.wrapping_add(credit.value);
            }
        } else if let Some(multicast) = L1Multicast::of(&entry) {
            let told = word_at(multicast.tell);
            if let Some(word) = told {
                self.words[u][word] = self.words[u][word].wrapping_add(1);
            }
            let shown = word_at(multicast.from).zip(word_at(multicast.to));
            for (from, to) in told.map(|word| (word, word)).into_iter().chain(shown) {
                let count = self.words[u][from];
                for (&tile, &reached) in &self.of {
                    if multicast.corners.contains(tile) && reached != u {
                        self.words[reached][to] = count;
                    }
                }
            }
        }
        true
    }

    /// Whether every word is as the program found it.
    fn cleared(&self) -> Result<(), CompiledError> {
        for (&tile, words) in self.tiles.iter().zip(&self.words) {
            if let Some(word) = words.iter().position(|&count| count != 0) {
                return Err(CompiledError::Uncleared {
                    tile,
                    word: word as u32,
                    left: words[word],
                });
            }
        }
        Ok(())
    }
}
