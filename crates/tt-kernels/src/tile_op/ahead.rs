//! Reads ahead (X8 of `docs/learnings/dataflow-compiler.md` §6): a lowered job's contraction
//! reads, which depend on no earlier op, moved out of its gathers so that a list placed before
//! the job (or on another unit, or before a barrier) can read them while other work runs. Each
//! read lands in the slots its gather named, so the job computes what it did, bit for bit.
//!
//! A read ahead is recognised by the mover's record alone (`record::GATHER` and its four
//! reference words); which reads may go ahead, and where the list goes, is the schedule's.

use tt_isa::dm::record::{self, GatherFlags, GatherWord, RefMarks};

use crate::tensor::{Job, Step};

/// A `GATHER` record and its two tensor references, two words each.
pub(super) const GATHER_ENTRIES: usize = 5;

/// Last in a list: its kernel waits for every read that went ahead of it.
pub(super) const WAIT_FOR_READS_AHEAD: [u32; 8] = {
    use tt_isa::dm::{op, WAIT_PREFETCH};
    [op::WAIT, WAIT_PREFETCH, 0, 0, 0, 0, 0, 0]
};

/// The first `n` gathers' contraction records split out of `job`'s lists, in order, each list
/// keeping what came before its record (a packed operand's reads). With `prefetch`, each record
/// reads ahead into its slots (`GatherFlags::PREFETCH` for `GatherFlags::STREAM`) for a later `WAIT_PREFETCH`.
pub fn take_reads(job: &mut Job, n: usize, prefetch: bool) -> Vec<[u32; 8]> {
    job.iter_mut()
        .filter_map(|step| match step {
            Step::List { entries, .. } => split(entries, prefetch),
            _ => None,
        })
        .take(n)
        .flatten()
        .collect()
}

/// [`take_reads`] with `prefetch`, pumped: the first `n` gathers' contraction records split out of
/// `job`'s lists as `GatherFlags::PREFETCH` reads, and the first list that gave one ending with the
/// `WAIT` that drains them (`dm::WAIT_PREFETCH`) before its kernel, as a unit's first run reads
/// ahead (`tile_op::lower`). The mover queues a prefetch and issues its reads in its wait loops, so
/// a list of these may run before a barrier without holding it (F4a.2, the idle units' lists).
/// Each read lands in the slots its gather named, so the job computes what it did, bit for bit.
pub fn take_reads_pumped(job: &mut Job, n: usize) -> Vec<[u32; 8]> {
    let mut reads = Vec::new();
    let mut first = None;
    let mut taken = 0;
    for (i, step) in job.iter_mut().enumerate() {
        if taken == n {
            break;
        }
        if let Step::List { entries, .. } = step {
            if let Some(r) = split(entries, true) {
                reads.extend(r);
                taken += 1;
                first.get_or_insert(i);
            }
        }
    }
    if let Some(Step::List { entries, .. }) = first.map(|i| &mut job[i]) {
        entries.push(WAIT_FOR_READS_AHEAD);
    }
    reads
}

/// One gather list's contraction record and what follows it, split out of `entries`, which keeps
/// what came before; `None` where it has none. With `prefetch`, the record reads ahead
/// ([`take_reads`]), and `None` where it may not: a `B` laid by column but read a tile at a time
/// (no `record::RefMarks::L1_BY_COLUMN`), which the mover reads ahead only by column, stays in place.
pub fn split(entries: &mut Vec<[u32; 8]>, prefetch: bool) -> Option<Vec<[u32; 8]>> {
    let at = entries.iter().position(|e| e[0] == record::GATHER)?;
    let b = entries.get(at + 3).map_or(RefMarks::empty(), RefMarks::of);
    if prefetch && b.contains(RefMarks::BY_COLUMN) && !b.contains(RefMarks::L1_BY_COLUMN) {
        return None;
    }
    let mut reads = entries.split_off(at);
    debug_assert!(reads.len() >= GATHER_ENTRIES);
    if prefetch {
        let word = GatherWord::from_bits(reads[0][1]);
        reads[0][1] = word
            .without(GatherFlags::STREAM)
            .with(GatherFlags::PREFETCH)
            .bits();
    }
    Some(reads)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list: a packed operand's read, then a `GATHER` whose `B` reference carries `b_marks`.
    fn list(b_marks: RefMarks) -> Vec<[u32; 8]> {
        let mut e = vec![[0u32; 8]; 1 + GATHER_ENTRIES];
        e[0][0] = tt_isa::dm::op::READ;
        e[1][0] = record::GATHER;
        e[1][1] = GatherFlags::STREAM.bits();
        b_marks.add_to(&mut e[4]);
        e
    }

    /// A `B` laid by column is read ahead only by column; read a tile at a time, its gather stays
    /// in its list (the mover refuses that read ahead, `record::gather_span`).
    #[test]
    fn a_weight_laid_by_column_is_read_ahead_only_by_column() {
        let by_column = RefMarks::BY_COLUMN;
        let in_l1_by_column = by_column | RefMarks::L1_BY_COLUMN;
        for (marks, ahead) in [
            (RefMarks::empty(), true),
            (in_l1_by_column, true),
            (by_column, false),
        ] {
            let mut entries = list(marks);
            let early = split(&mut entries, true);
            assert_eq!(early.is_some(), ahead, "{marks:?}");
            if let Some(early) = early {
                assert_eq!(entries.len(), 1, "the operand's read stays");
                assert_eq!(early[0][1], GatherFlags::PREFETCH.bits(), "{marks:?}");
            } else {
                assert_eq!(entries, list(marks), "left as it was");
            }
            // Split to run elsewhere in its turn (no read ahead), any layout moves.
            assert!(split(&mut list(marks), false).is_some(), "{marks:?}");
        }
    }
}
