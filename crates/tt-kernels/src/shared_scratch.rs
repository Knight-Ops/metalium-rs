//! GDDR that live traces keep only as scratch, shared by the captures after them
//! (`docs/plans/traced-execution.md`, "Traces share their scratch").
//!
//! Every trace of a session runs alone: its last barrier counts every unit's arrival, every unit's
//! stream ends past it, and the next trace starts behind it. So what a capture freed for good
//! before it ended (its pool, [`crate::tensor::DramAlloc::take_pool`]) holds nothing between two
//! replays, and another trace may write it.
//!
//! Each byte here counts who has it: a live trace, a capture under way, or a tensor of one.
//! It returns to the free lists when the last gives it up.

use std::collections::BTreeMap;

/// Per channel, `offset -> (bytes, owners)`: disjoint ranges, none with no owner.
#[derive(Clone, Debug, Default)]
pub(crate) struct Shared {
    ranges: Vec<BTreeMap<u64, (u64, u32)>>,
}

impl Shared {
    pub fn new(channels: usize) -> Self {
        Shared {
            ranges: vec![BTreeMap::new(); channels],
        }
    }

    /// The parts of `[at, at + len)` on channel `i`, in order, and whether each is shared.
    fn parts(&self, i: usize, at: u64, len: u64) -> Vec<(u64, u64, bool)> {
        let end = at + len;
        let r = &self.ranges[i];
        let first = match r.range(..=at).next_back() {
            Some((&s, &(l, _))) if s + l > at => s,
            _ => at,
        };
        let mut out = Vec::new();
        let mut from = at;
        for (&s, &(l, _)) in r.range(first..end) {
            let (lo, hi) = (s.max(at), (s + l).min(end));
            if from < lo {
                out.push((from, lo - from, false));
            }
            out.push((lo, hi - lo, true));
            from = hi;
        }
        if from < end {
            out.push((from, end - from, false));
        }
        out
    }

    /// Make `at` a range's edge.
    fn split(&mut self, i: usize, at: u64) {
        let r = &mut self.ranges[i];
        let Some((&s, &(l, n))) = r.range(..at).next_back() else {
            return;
        };
        if s + l > at {
            r.insert(s, (at - s, n));
            r.insert(at, (s + l - at, n));
        }
    }

    /// One owner more of what of `[at, at + len)` is shared.
    pub fn hold(&mut self, i: usize, at: u64, len: u64) {
        self.split(i, at);
        self.split(i, at + len);
        for (_, (_, n)) in self.ranges[i].range_mut(at..at + len) {
            *n += 1;
        }
    }

    /// Share what of `[at, at + len)` is not yet, with its one owner; the rest keeps the owners it
    /// has, the caller among them.
    pub fn adopt(&mut self, i: usize, at: u64, len: u64) {
        for (s, l, shared) in self.parts(i, at, len) {
            if !shared {
                self.ranges[i].insert(s, (l, 1));
            }
        }
    }

    /// One owner of `[at, at + len)` less: the parts nobody has now, those never shared among them.
    pub fn give_up(&mut self, i: usize, at: u64, len: u64) -> Vec<(u64, u64)> {
        self.split(i, at);
        self.split(i, at + len);
        let mut free = Vec::new();
        for (s, l, shared) in self.parts(i, at, len) {
            if !shared {
                free.push((s, l));
                continue;
            }
            let (_, n) = self.ranges[i].get_mut(&s).expect("split above");
            *n -= 1;
            if *n == 0 {
                self.ranges[i].remove(&s);
                free.push((s, l));
            }
        }
        free
    }

    /// What of `[at, at + len)` is shared.
    pub fn within(&self, i: usize, at: u64, len: u64) -> impl Iterator<Item = (u64, u64)> {
        let parts = self.parts(i, at, len).into_iter();
        parts.filter(|p| p.2).map(|(s, l, _)| (s, l))
    }

    /// Every range, `(channel, offset, bytes)`.
    pub fn all(&self) -> impl Iterator<Item = (usize, u64, u64)> + '_ {
        let channels = self.ranges.iter().enumerate();
        channels.flat_map(|(i, r)| r.iter().map(move |(&s, &(l, _))| (i, s, l)))
    }

    pub fn bytes(&self) -> u64 {
        self.all().map(|(.., l)| l).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{DramAlloc, Placement};

    fn next(s: &mut u64, m: u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*s >> 33) % m
    }

    /// Against a count a byte, over random holds, adoptions and give-ups.
    #[test]
    fn owners_are_counted_byte_by_byte() {
        for seed in 1..60u64 {
            let mut s = seed;
            let mut shared = Shared::new(1);
            let mut bytes = [0u32; 64];
            for step in 0..200 {
                let at = next(&mut s, 60);
                let len = 1 + next(&mut s, 64 - at);
                let span = at as usize..(at + len) as usize;
                match next(&mut s, 3) {
                    0 => {
                        shared.hold(0, at, len);
                        bytes[span]
                            .iter_mut()
                            .filter(|b| **b > 0)
                            .for_each(|b| *b += 1);
                    }
                    1 => {
                        shared.adopt(0, at, len);
                        bytes[span].iter_mut().for_each(|b| *b = (*b).max(1));
                    }
                    _ => {
                        let mut freed = [false; 64];
                        for (a, l) in shared.give_up(0, at, len) {
                            freed[a as usize..(a + l) as usize].fill(true);
                        }
                        for k in span {
                            assert_eq!(freed[k], bytes[k] <= 1, "seed {seed} step {step} byte {k}");
                            bytes[k] = bytes[k].saturating_sub(1);
                        }
                    }
                }
                let mut seen = [0u32; 64];
                for (&a, &(l, n)) in &shared.ranges[0] {
                    seen[a as usize..(a + l) as usize].fill(n);
                }
                assert_eq!(seen, bytes, "seed {seed} step {step}");
            }
        }
    }

    fn alloc() -> DramAlloc {
        DramAlloc::new(&tt_isa::dram::Dram::FULL)
    }

    fn base(p: &Placement) -> u64 {
        p.extents().next().unwrap().1
    }

    /// A capture of tensors of `sizes` slots a channel, each freed as the next is made but those
    /// `kept` names: its ranges, and what is alive.
    fn capture(
        a: &mut DramAlloc,
        sizes: &[usize],
        kept: &[usize],
        share: bool,
    ) -> (Vec<(usize, u64, u64)>, Vec<Placement>, bool) {
        let n = a.channel_count();
        a.start_log();
        a.start_pool();
        if share {
            a.share_scratch((0..sizes.len()).map(|t| !kept.contains(&t)).collect());
        }
        let mut alive = Vec::new();
        let mut last: Option<Placement> = None;
        for (t, &slots) in sizes.iter().enumerate() {
            let p = a.alloc(slots * n).unwrap();
            if let Some(q) = last.take() {
                assert!(a.give_to_pool(&q));
            }
            match kept.contains(&t) {
                true => alive.push(p),
                false => last = Some(p),
            }
        }
        if let Some(q) = last {
            assert!(a.give_to_pool(&q));
        }
        a.take_log();
        let pool = a.take_pool(true);
        (pool.ranges, alive, pool.outlived)
    }

    fn overlap(p: &Placement, ranges: &[(usize, u64, u64)]) -> bool {
        let mine: Vec<_> = p.extents().collect();
        ranges.iter().any(|&(i, at, len)| {
            let (_, b, l) = mine[i];
            b < at + len && at < b + l
        })
    }

    /// Two traces cost the larger's scratch; what outlives a capture is in no other's; every byte
    /// comes back whichever is released first.
    #[test]
    fn a_later_capture_takes_an_earlier_ones_scratch_and_every_byte_comes_back() {
        for first_out in [0, 1] {
            let mut a = alloc();
            let whole = a.free_bytes_total();
            let (one, keep1, _) = capture(&mut a, &[20, 5, 3, 8], &[2], true);
            let after_one = a.free_bytes_total();
            let (two, keep2, outlived) = capture(&mut a, &[4, 8, 2, 6, 3], &[2, 4], true);
            assert!(!outlived);
            let kept: u64 = keep2.iter().flat_map(|p| p.extents()).map(|e| e.2).sum();
            assert_eq!(after_one - a.free_bytes_total(), kept, "only what it keeps");
            for p in &keep2 {
                assert!(!overlap(p, &one) && !overlap(p, &two));
            }
            assert!(keep1.iter().all(|p| !overlap(p, &two)));
            let traces = [&one, &two];
            a.free_ranges(traces[first_out]);
            for p in keep1.iter().chain(&keep2) {
                a.free(p);
            }
            assert!(a.free_bytes_total() < whole, "the other still has its own");
            a.free_ranges(traces[1 - first_out]);
            assert_eq!(a.free_bytes_total(), whole);
            assert_eq!(a.shared_bytes(), 0);
        }
    }

    /// A capture that was not told what outlives it shares nothing.
    #[test]
    fn a_capture_that_knows_no_tensors_shares_nothing() {
        let mut a = alloc();
        let (one, ..) = capture(&mut a, &[8, 5], &[], true);
        let (two, ..) = capture(&mut a, &[8, 5], &[], false);
        for &(i, at, len) in &two {
            let apart = |&&(j, b, l): &&(usize, u64, u64)| i != j || at + len <= b || b + l <= at;
            assert_eq!(one.iter().filter(apart).count(), one.len());
        }
    }

    /// A tensor said to die that is alive at the end is reported, and its slots go back neither to
    /// the free lists while the first trace has them, nor twice.
    #[test]
    fn a_tensor_that_outlives_against_its_plan_is_reported_and_costs_nothing() {
        for tensor_first in [false, true] {
            let mut a = alloc();
            let n = a.channel_count();
            let whole = a.free_bytes_total();
            let (one, ..) = capture(&mut a, &[8, 5], &[], true);
            let held = a.free_bytes_total();
            a.start_log();
            a.start_pool();
            a.share_scratch(vec![true; 2]);
            let p = a.alloc(4 * n).unwrap();
            assert!(overlap(&p, &one));
            a.take_log();
            let pool = a.take_pool(true);
            assert!(pool.outlived);
            a.free_ranges(&pool.ranges);
            assert_eq!(a.free_bytes_total(), held);
            if tensor_first {
                a.free(&p);
                assert_eq!(a.free_bytes_total(), held, "the first trace's still");
                a.free_ranges(&one);
            } else {
                a.free_ranges(&one);
                assert!(a.free_bytes_total() < whole, "the tensor's still");
                a.free(&p);
            }
            assert_eq!(a.free_bytes_total(), whole);
        }
    }

    /// What crosses between cards stays a trace's own: a landing tensor takes no shared slots and
    /// gives none, and one sent in the last exchange is reported as outliving the capture.
    #[test]
    fn what_crosses_between_cards_is_not_shared() {
        let mut a = alloc();
        let n = a.channel_count();
        a.start_log();
        a.start_pool();
        let mut lands = Vec::new();
        let mut sent = Vec::new();
        for _ in 0..5 {
            let part = a.alloc(n).unwrap();
            let land = a.landing(|a| a.alloc(n)).unwrap();
            a.note_exchange([&part].into_iter(), true);
            assert!(a.give_to_pool(&part) && a.give_to_pool(&land));
            lands.push(land);
            sent.push(part);
        }
        a.take_log();
        let pool = a.take_pool(true);
        let shared: Vec<_> = a.shared_ranges().collect();
        assert!(!shared.is_empty());
        assert!(lands.iter().all(|p| !overlap(p, &shared)));
        // The last exchange's part: no exchange after it says the other card has it.
        assert_eq!(pool.held, [sent[4].serial()]);
        assert!(!overlap(&sent[4], &shared) && overlap(&sent[3], &shared));
        // A later capture's landing keeps out of the shared slots.
        a.start_log();
        a.start_pool();
        a.share_scratch(vec![true; 4]);
        let land = a.landing(|a| a.alloc(n)).unwrap();
        assert!(!overlap(&land, &shared));
        let part = a.alloc(n).unwrap();
        assert!(overlap(&part, &shared));
        // Sent last though its plan did not say so: reported.
        a.note_exchange([&part].into_iter(), true);
        assert!(a.give_to_pool(&part) && a.give_to_pool(&land));
        assert!(a.take_pool(true).outlived);
        assert_eq!(base(&part) % tt_isa::dm::TILE_SLOT, 0);
    }

    /// A capture paused for a measurement: what runs meanwhile takes none of the scratch, and may
    /// release its own traces; the capture finds its slots as they were.
    #[test]
    fn a_paused_capture_finds_its_shared_slots_again() {
        let mut a = alloc();
        let n = a.channel_count();
        let whole = a.free_bytes_total();
        let (one, ..) = capture(&mut a, &[8, 5], &[], true);
        a.start_log();
        a.start_pool();
        a.share_scratch(vec![true; 2]);
        let p = a.alloc(4 * n).unwrap();
        let paused = a.suspend();
        let (inner, ..) = capture(&mut a, &[6, 2], &[], false);
        a.free_ranges(&inner);
        // The first trace is released while it is paused.
        a.free_ranges(&one);
        a.resume(paused);
        let q = a.alloc(4 * n).unwrap();
        assert!(!overlap(
            &q,
            &p.extents()
                .map(|(_, b, l)| (0, b, l))
                .take(1)
                .collect::<Vec<_>>()
        ));
        assert!(a.give_to_pool(&p) && a.give_to_pool(&q));
        a.take_log();
        let pool = a.take_pool(true);
        assert!(!pool.outlived);
        a.free_ranges(&pool.ranges);
        assert_eq!(a.free_bytes_total(), whole);
    }
}
