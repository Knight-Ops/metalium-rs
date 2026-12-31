//! Counts of the program bytes each tile of a capture, and each of its ops, asks its cache for.

use std::collections::{BTreeSet, HashMap, HashSet};

use tt_isa::noc::{Noc0, NocCoord};

use crate::trace;

/// What a capture counts of the programs it is given ([`trace::Capture::programs`]): its own from its
/// first op on, whatever a capture begun while it is paused, or another session's, counts meanwhile.
#[derive(Default)]
pub(crate) struct ProgramMeters {
    by_label: ProgramMeter,
    by_op: OpPrograms,
}

/// A capture's program bytes on each unit, by the op that first placed or met each program there
/// (`Session::op_label`), each program counted once a unit: what a refusal for room names. The first
/// unit runs a part of every op, so it holds every distinct program the trace has
/// (`docs/guide/traced-execution.md`).
#[derive(Default)]
struct ProgramMeter {
    seen: HashSet<(u8, u8, u64)>,
    bytes: HashMap<(u8, u8, &'static str), u64>,
}

/// The programs each captured op adds to the capture ([`trace::OpCost`]): every program placed
/// (a segment's, a setup's, a held one), counted the first time the capture meets it on a unit
/// and charged to the op being queued. Apart from [`ProgramMeter`], which counts segments' only
/// and by label.
#[derive(Default)]
struct OpPrograms {
    seen: HashSet<(u8, u8, u64)>,
    /// Since the last op was recorded: per unit, programs and bytes.
    pending: HashMap<(u8, u8), (u32, u64)>,
    /// And their hashes, each once.
    hashes: BTreeSet<u64>,
}

impl ProgramMeters {
    /// Count the program `h` of `words` words, which a segment of the op labelled `label` runs on
    /// `tile`, unless the capture met it there before.
    pub(super) fn segment(
        &mut self,
        tile: NocCoord<Noc0>,
        h: u64,
        words: usize,
        label: &'static str,
    ) {
        let m = &mut self.by_label;
        if m.seen.insert((tile.x(), tile.y(), h)) {
            *m.bytes.entry((tile.x(), tile.y(), label)).or_default() += cached(words);
        }
        self.setup(tile, h, words);
    }

    /// [`ProgramMeters::segment`] of a program that no segment names, a setup's or a held one: the op's
    /// being queued, and no label's.
    pub(super) fn setup(&mut self, tile: NocCoord<Noc0>, h: u64, words: usize) {
        let m = &mut self.by_op;
        if m.seen.insert((tile.x(), tile.y(), h)) {
            let e = m.pending.entry((tile.x(), tile.y())).or_default();
            e.0 += 1;
            e.1 += cached(words);
            m.hashes.insert(h);
        }
    }

    /// What was counted since the last call: an op's cost, and the programs' hashes.
    pub(super) fn take_op(&mut self) -> (trace::OpCost, Vec<u64>) {
        let mut cost = trace::OpCost::default();
        for (_, (n, b)) in self.by_op.pending.drain() {
            cost.programs += n;
            cost.programs_busiest = cost.programs_busiest.max(n);
            cost.program_bytes += b;
            cost.program_bytes_busiest = cost.program_bytes_busiest.max(b);
        }
        let hashes = std::mem::take(&mut self.by_op.hashes);
        (cost, hashes.into_iter().collect())
    }

    /// The ten largest ops on `tile`, bytes and op, largest first, and the unit's total: what the
    /// capture's programs there are.
    pub(super) fn largest(&self, tile: NocCoord<Noc0>) -> (Vec<(u64, &'static str)>, u64) {
        let there = (self.by_label.bytes.iter())
            .filter(|((x, y, _), _)| (*x, *y) == (tile.x(), tile.y()))
            .map(|((_, _, label), &b)| (b, *label));
        let mut ops: Vec<(u64, &'static str)> = there.collect();
        ops.sort_unstable_by(|a, b| b.cmp(a));
        let total = ops.iter().map(|(b, _)| b).sum();
        ops.truncate(10);
        (ops, total)
    }
}

/// The bytes a program of `words` words takes in a cache.
fn cached(words: usize) -> u64 {
    (words as u64 * 4).next_multiple_of(16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program counts once a tile, for the op that met it first, and an op's count starts at nothing.
    #[test]
    fn a_program_is_the_first_op_s_that_met_it_on_a_tile() {
        let [a, b] = [1, 2].map(|x| NocCoord::<Noc0>::new(x, 2).unwrap());
        let mut m = ProgramMeters::default();
        m.segment(a, 7, 5, "first");
        m.segment(a, 7, 5, "first");
        m.segment(a, 8, 4, "first");
        m.segment(b, 7, 5, "first");
        let (cost, hashes) = m.take_op();
        assert_eq!((cost.programs, cost.programs_busiest), (3, 2));
        assert_eq!((cost.program_bytes, cost.program_bytes_busiest), (80, 48));
        assert_eq!(hashes, [7, 8]);
        m.segment(a, 8, 4, "second");
        m.setup(a, 9, 1);
        let (cost, hashes) = m.take_op();
        assert_eq!((cost.programs, cost.program_bytes), (1, 16));
        assert_eq!(hashes, [9]);
        assert_eq!(m.largest(a), (vec![(48, "first")], 48), "no setup's");
        assert_eq!(m.take_op(), (trace::OpCost::default(), Vec::new()));
    }
}
