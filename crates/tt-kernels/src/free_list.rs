//! Free space in one address range: what the GDDR allocator keeps a channel, a program cache a
//! unit's L1, and a session's shared scratch a channel.

// Addresses and lengths of card memory become words here: a cast that could cut one is checked.
#![cfg_attr(not(test), warn(clippy::cast_possible_truncation))]

use std::collections::BTreeMap;

use crate::codec::{Reader, Writer};

/// Disjoint runs of bytes, `offset -> bytes`, none empty and no two adjacent: a run given back
/// joins those it meets.
///
/// First fit takes the lowest run that is long enough, from its start. Addresses follow from that
/// and are in saved plans and traces, so the rule is part of what those are keyed on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct IntervalFreeList(BTreeMap<u64, u64>);

impl IntervalFreeList {
    /// One free run, `bytes` from `at` on; nothing free if `bytes` is 0.
    pub(crate) fn whole(at: u64, bytes: u64) -> Self {
        let mut free = Self::default();
        free.cover(at, bytes);
        free
    }

    /// The runs, `(offset, bytes)`, lowest first.
    pub(crate) fn runs(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.0.iter().map(|(&at, &len)| (at, len))
    }

    /// The runs that start below `end`, lowest first.
    pub(crate) fn runs_below(&self, end: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.0.range(..end).map(|(&at, &len)| (at, len))
    }

    #[cfg(test)]
    pub(crate) fn run_count(&self) -> usize {
        self.0.len()
    }

    /// The free bytes of every run together.
    pub(crate) fn total(&self) -> u64 {
        self.0.values().sum()
    }

    /// The longest run's bytes: 0 with nothing free.
    pub(crate) fn largest(&self) -> u64 {
        self.0.values().copied().max().unwrap_or(0)
    }

    /// Where the lowest run of at least `bytes` starts.
    pub(crate) fn first_fit(&self, bytes: u64) -> Option<u64> {
        self.runs().find(|&(_, len)| len >= bytes).map(|(at, _)| at)
    }

    /// Take `bytes` from the start of the lowest run that has them, and say where.
    pub(crate) fn take(&mut self, bytes: u64) -> Option<u64> {
        let at = self.first_fit(bytes)?;
        self.carve(at, bytes);
        Some(at)
    }

    /// Whether every byte of `[at, at + bytes)` is free.
    pub(crate) fn holds(&self, at: u64, bytes: u64) -> bool {
        self.around(at)
            .is_some_and(|(start, len)| at + bytes <= start + len)
    }

    /// Take `[at, at + bytes)` out of the run that holds it.
    ///
    /// Panics where they are not all free: the caller found them so.
    pub(crate) fn carve(&mut self, at: u64, bytes: u64) {
        let (start, len) = self
            .around(at)
            .filter(|&(start, len)| at + bytes <= start + len)
            .expect("the bytes are free");
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if start + len > at + bytes {
            self.0.insert(at + bytes, start + len - at - bytes);
        }
    }

    /// Give `[at, at + bytes)` back, none of it free now. Returns the run it is part of then.
    pub(crate) fn release(&mut self, at: u64, bytes: u64) -> (u64, u64) {
        debug_assert!(
            self.around((at + bytes).saturating_sub(1))
                .is_none_or(|(p, n)| p + n <= at),
            "{at:#x}..{:#x} given back twice",
            at + bytes
        );
        let (mut at, mut len) = (at, bytes);
        if let Some((p, plen)) = self.0.range(..at).next_back().map(|(&p, &n)| (p, n)) {
            if p + plen == at {
                self.0.remove(&p);
                at = p;
                len += plen;
            }
        }
        if let Some(next) = self.0.remove(&(at + len)) {
            len += next;
        }
        self.0.insert(at, len);
        (at, len)
    }

    /// Make `[at, at + bytes)` free, whatever of it is already: the list as a set of bytes.
    pub(crate) fn cover(&mut self, at: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let (mut from, mut to) = (at, at + bytes);
        // Those that meet it, adjacent ones too, from the last that starts before its end.
        while let Some((start, len)) = self.around(to).filter(|&(s, l)| s + l >= from) {
            self.0.remove(&start);
            (from, to) = (from.min(start), to.max(start + len));
        }
        self.0.insert(from, to - from);
    }

    /// The last run that starts at `at` or below it.
    fn around(&self, at: u64) -> Option<(u64, u64)> {
        let run = self.0.range(..=at).next_back();
        run.map(|(&start, &len)| (start, len))
    }

    pub(crate) fn write_to(&self, w: &mut Writer) {
        w.len(self.0.len());
        for (at, len) in self.runs() {
            w.u64(at);
            w.u64(len);
        }
    }

    /// What [`IntervalFreeList::write_to`] wrote; `None` for runs that are no free list.
    pub(crate) fn read_from(r: &mut Reader<'_>) -> Option<Self> {
        let runs = r.all(|r| Some((r.u64()?, r.u64()?)))?;
        let mut end = None;
        for &(at, len) in &runs {
            let apart = end.is_none_or(|end| at > end);
            if len == 0 || !apart {
                return None;
            }
            end = Some(at.checked_add(len)?);
        }
        Some(IntervalFreeList(runs.into_iter().collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule written out over a bare map: the reference for the addresses the list gives.
    mod written_out {
        use std::collections::BTreeMap;

        pub fn take(free: &mut BTreeMap<u64, u64>, bytes: u64) -> Option<u64> {
            let (&at, &len) = free.iter().find(|(_, &len)| len >= bytes)?;
            free.remove(&at);
            if len > bytes {
                free.insert(at + bytes, len - bytes);
            }
            Some(at)
        }

        pub fn carve(free: &mut BTreeMap<u64, u64>, at: u64, bytes: u64) {
            let (&start, &len) = free
                .range(..=at)
                .next_back()
                .filter(|(&s, &l)| s + l >= at + bytes)
                .expect("the bytes are free");
            free.remove(&start);
            if at > start {
                free.insert(start, at - start);
            }
            if start + len > at + bytes {
                free.insert(at + bytes, start + len - at - bytes);
            }
        }

        pub fn release(free: &mut BTreeMap<u64, u64>, at: u64, len: u64) -> (u64, u64) {
            let (mut at, mut len) = (at, len);
            if let Some((&p, &plen)) = free.range(..at).next_back() {
                if p + plen == at {
                    free.remove(&p);
                    at = p;
                    len += plen;
                }
            }
            if let Some(&nlen) = free.get(&(at + len)) {
                free.remove(&(at + len));
                len += nlen;
            }
            free.insert(at, len);
            (at, len)
        }
    }

    fn random(seed: u64) -> impl FnMut(u64) -> u64 {
        let mut s = seed;
        move |n| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 33) % n
        }
    }

    /// The same takes, carvings and releases give the same addresses and leave the same runs.
    #[test]
    fn it_gives_the_addresses_of_the_rule_written_out() {
        const ROOM: u64 = 1 << 14;
        for seed in 0..200 {
            let mut rand = random(seed);
            let mut free = IntervalFreeList::whole(64, ROOM);
            let mut reference = BTreeMap::from([(64, ROOM)]);
            let mut taken: Vec<(u64, u64)> = Vec::new();
            for step in 0..400 {
                let what = format!("seed {seed}, step {step}");
                match rand(8) {
                    0..=3 => {
                        let bytes = 16 * (1 + rand(48));
                        let fit = free.first_fit(bytes);
                        let at = free.take(bytes);
                        assert_eq!(at, fit, "{what}");
                        assert_eq!(at, written_out::take(&mut reference, bytes), "{what}");
                        taken.extend(at.map(|at| (at, bytes)));
                    }
                    4 => {
                        // Somewhere inside a run, as a restored program's own place is.
                        let runs: Vec<_> = free.runs().collect();
                        let Some(&(start, len)) = runs.get(rand(runs.len().max(1) as u64) as usize)
                        else {
                            continue;
                        };
                        let skip = 16 * rand(len / 16);
                        let bytes = 16 * (1 + rand((len - skip) / 16));
                        assert!(free.holds(start + skip, bytes), "{what}");
                        free.carve(start + skip, bytes);
                        written_out::carve(&mut reference, start + skip, bytes);
                        assert!(!free.holds(start + skip, bytes), "{what}");
                        taken.push((start + skip, bytes));
                    }
                    _ if !taken.is_empty() => {
                        let (at, bytes) = taken.swap_remove(rand(taken.len() as u64) as usize);
                        let run = free.release(at, bytes);
                        let expected = written_out::release(&mut reference, at, bytes);
                        assert_eq!(run, expected, "{what}");
                    }
                    _ => {}
                }
                assert_eq!(free.0, reference, "{what}");
                assert_eq!(free.total(), reference.values().sum::<u64>(), "{what}");
            }
            for (at, bytes) in taken {
                free.release(at, bytes);
            }
            assert_eq!(free, IntervalFreeList::whole(64, ROOM), "whole again");
        }
    }

    #[test]
    fn a_refused_take_leaves_the_list_as_it_was() {
        let mut free = IntervalFreeList::whole(0, 64);
        free.carve(16, 16);
        let before = free.clone();
        assert_eq!(
            (free.take(48), free.largest(), free.total()),
            (None, 32, 48)
        );
        assert_eq!(free, before);
        assert_eq!(IntervalFreeList::whole(8, 0).run_count(), 0);
    }

    #[test]
    #[cfg_attr(not(debug_assertions), ignore = "checked in a debug build only")]
    #[should_panic(expected = "given back twice")]
    fn bytes_given_back_twice_are_caught() {
        let mut free = IntervalFreeList::whole(0, 64);
        free.carve(16, 32);
        free.release(16, 16);
        free.release(24, 16);
    }

    #[test]
    fn it_reads_back_what_it_wrote_and_nothing_else() {
        let mut free = IntervalFreeList::whole(0, 4096);
        free.carve(64, 64);
        free.carve(1024, 512);
        let mut w = Writer::default();
        free.write_to(&mut w);
        assert_eq!(IntervalFreeList::read_from(&mut Reader(&w.0)), Some(free));
        for (what, runs) in [
            ("empty", vec![(0, 0)]),
            ("adjacent", vec![(0, 16), (16, 16)]),
            ("overlapping", vec![(0, 32), (16, 32)]),
            ("out of order", vec![(64, 16), (0, 16)]),
            ("past the end", vec![(u64::MAX, 16)]),
        ] {
            let mut w = Writer::default();
            w.all(&runs, |w, &(at, len)| {
                w.u64(at);
                w.u64(len);
            });
            assert_eq!(
                IntervalFreeList::read_from(&mut Reader(&w.0)),
                None,
                "{what}"
            );
        }
    }
}
