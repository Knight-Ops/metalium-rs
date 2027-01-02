//! Programs broken on purpose: the gates' negative controls.

use tt_isa::dm::record::{self, GatherFlags, TensorRef};
use tt_isa::dm::words::{Credit, L1Multicast, Move};
use tt_isa::noc::grid::TENSIX_ROWS;

use super::CompiledProgram;
use crate::job::{Entry, IDLE};
use crate::tensor::{Job, Step};

/// What to break in a program that was right. The first two pass every check, and make a wrong product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Forgery {
    /// Two units hold each other's strip of `A`.
    SwappedStrips,
    /// A chunk of `B` read from a tile further on.
    WrongStride,
    /// A credit not sent, which a unit waits for.
    DroppedCredit,
    /// A count not taken back.
    KeptCount,
    /// A multicast that reaches past the session's tiles.
    StrayMulticast,
    /// The result not declared as written.
    UndeclaredResult,
}

impl CompiledProgram {
    /// Breaks the program so; `false` where it has nothing of the kind.
    pub fn forge(&mut self, how: Forgery) -> bool {
        let jobs = &mut self.work.jobs;
        // A count taken back is added as its negative.
        let takes = |credit: Credit| credit.value as i32 <= 0;
        let idle = |entry: &mut [Entry]| entry[0] = IDLE;
        match how {
            Forgery::SwappedStrips => swap_strips(jobs),
            Forgery::WrongStride => first(jobs, |entry| match gather(entry) {
                Some(g) if g.word.contains(GatherFlags::A_RESIDENT) => {
                    let Ok(mut b) = TensorRef::decode([entry[3], entry[4]]) else {
                        return false;
                    };
                    b.first += 1;
                    entry[3..5].copy_from_slice(&b.encode());
                    true
                }
                _ => swap_slots(entry),
            }),
            Forgery::DroppedCredit => first(jobs, |entry| {
                let drops = Credit::of(&entry[0]).is_some_and(|c| !takes(c));
                if drops {
                    idle(entry);
                }
                drops
            }),
            Forgery::KeptCount => first(jobs, |entry| {
                let drops = Credit::of(&entry[0]).is_some_and(takes);
                if drops {
                    idle(entry);
                }
                drops
            }),
            Forgery::StrayMulticast => first(jobs, |entry| {
                let Some(mut multicast) = L1Multicast::of(&entry[0]) else {
                    return false;
                };
                multicast.corners.end.1 = *TENSIX_ROWS.end();
                entry[0] = multicast.encode();
                true
            }),
            Forgery::UndeclaredResult => {
                self.work.desc.writes.clear();
                true
            }
        }
    }
}

/// `change` given each entry and what follows it in its list, until it has changed one.
fn first(jobs: &mut [Job], mut change: impl FnMut(&mut [Entry]) -> bool) -> bool {
    jobs.iter_mut().flat_map(lists).any(|list| {
        let mut at = 0;
        while at < list.len() {
            let len = record::len(list[at][0]).max(1);
            if change(&mut list[at..]) {
                return true;
            }
            at += len;
        }
        false
    })
}

fn lists(job: &mut Job) -> Vec<&mut Vec<Entry>> {
    let mut lists = Vec::new();
    for step in job {
        match step {
            Step::List { entries, .. } => lists.push(entries),
            Step::Transfer { batches, .. } => {
                for batch in batches {
                    lists.extend([&mut batch.read, &mut batch.write]);
                }
            }
            Step::Kernel { .. } => {}
        }
    }
    lists
}

fn gather(entry: &[Entry]) -> Option<record::Gather> {
    record::Gather::of(&entry[0]).filter(|_| entry.len() >= record::len(entry[0][0]))
}

/// Two reads that follow each other landing in each other's slots.
fn swap_slots(entries: &mut [Entry]) -> bool {
    let [one, two, ..] = entries else {
        return false;
    };
    let (Some(mut a), Some(mut b)) = (Move::of(one), Move::of(two)) else {
        return false;
    };
    if a.op.writes() || a.len != b.len || a.op != b.op {
        return false;
    }
    std::mem::swap(&mut a.l1, &mut b.l1);
    (*one, *two) = (a.encode(), b.encode());
    true
}

/// The first two units whose strips are as high and not the same, each given the other's.
fn swap_strips(jobs: &mut [Job]) -> bool {
    let strip = |g: &record::Gather| g.word.contains(GatherFlags::B_RESIDENT);
    let mut of: Vec<(usize, u32, u32)> = Vec::new();
    for (u, job) in jobs.iter_mut().enumerate() {
        let found = lists(job).into_iter().flatten().find_map(|e| {
            let g = record::Gather::of(e).filter(strip)?;
            Some((u, g.i0, g.rows))
        });
        of.extend(found);
    }
    let pair = of.iter().enumerate().find_map(|(i, a)| {
        let other = of[i + 1..].iter().find(|b| b.1 != a.1 && b.2 == a.2)?;
        Some((*a, *other))
    });
    let Some((a, b)) = pair else {
        return false;
    };
    for (unit, to) in [(a.0, b.1), (b.0, a.1)] {
        for entry in lists(&mut jobs[unit]).into_iter().flatten() {
            if let Some(mut g) = record::Gather::of(entry).filter(strip) {
                g.i0 = to;
                *entry = g.encode();
            }
        }
    }
    true
}
