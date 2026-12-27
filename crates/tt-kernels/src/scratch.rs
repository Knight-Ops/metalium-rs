//! Sets of GDDR a channel: what the traces of one session keep of each other's scratch.
//!
//! A trace's scratch is what its capture allocated, freed and holds no tensor in at its end: every replay
//! writes it before reading it. Traces of one session run one after another (a replay's units each wait for
//! every op queued before it), so a later capture may take an earlier trace's scratch for its own
//! (`Session::set_scratch_sharing`). There is no arena: the scratch there is to share is the union of the live
//! traces', and a trace's release gives back what no other's covers.

use std::collections::BTreeMap;

/// `(channel index, offset, bytes)`.
pub(crate) type Range = (usize, u64, u64);

/// Disjoint, coalesced ranges a channel.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ranges(Vec<BTreeMap<u64, u64>>);

impl Ranges {
    pub(crate) fn of(ranges: impl IntoIterator<Item = Range>) -> Ranges {
        let mut out = Ranges::default();
        ranges.into_iter().for_each(|r| out.add(r));
        out
    }

    /// `r` as well, whatever of it is there already.
    pub(crate) fn add(&mut self, (channel, at, len): Range) {
        if len == 0 {
            return;
        }
        if self.0.len() <= channel {
            self.0.resize(channel + 1, BTreeMap::new());
        }
        let of = &mut self.0[channel];
        let (mut from, mut to) = (at, at + len);
        // Those that meet it, adjacent ones too, from the last that starts before its end.
        while let Some((&a, &l)) = of.range(..=to).next_back().filter(|(&a, &l)| a + l >= from) {
            of.remove(&a);
            (from, to) = (from.min(a), to.max(a + l));
        }
        of.insert(from, to - from);
    }

    /// What is here and not in `other`.
    pub(crate) fn minus(&self, other: &Ranges) -> Ranges {
        let mut out = Ranges::default();
        for (c, at, len) in self.iter() {
            let (mut from, to) = (at, at + len);
            for (&a, &l) in other.0.get(c).into_iter().flat_map(|o| o.range(..to)) {
                if a + l <= from {
                    continue;
                }
                out.add((c, from, a.saturating_sub(from)));
                from = from.max(a + l);
            }
            out.add((c, from, to.saturating_sub(from)));
        }
        out
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = Range> + '_ {
        let channels = self.0.iter().enumerate();
        channels.flat_map(|(c, of)| of.iter().map(move |(&at, &len)| (c, at, len)))
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.iter().map(|r| r.2).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Ranges`] against a set of bytes, over random adds and differences.
    #[test]
    fn ranges_are_the_sets_of_their_bytes() {
        let mut s = 7u64;
        let mut rand = |n: u64| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 33) % n
        };
        for _ in 0..2_000 {
            let mut sets = [vec![[false; 64]; 2], vec![[false; 64]; 2]];
            let mut ranges = [Ranges::default(), Ranges::default()];
            for (set, of) in sets.iter_mut().zip(&mut ranges) {
                for _ in 0..rand(7) {
                    let (c, at) = (rand(2) as usize, rand(60));
                    let len = rand(64 - at);
                    of.add((c, at, len));
                    set[c][at as usize..(at + len) as usize].fill(true);
                }
            }
            let bytes = |r: &Ranges| {
                let mut set = vec![[false; 64]; 2];
                for (c, at, len) in r.iter() {
                    let of = &mut set[c][at as usize..(at + len) as usize];
                    assert!(!of.contains(&true) && len > 0, "disjoint, none empty");
                    of.fill(true);
                    // Coalesced: the byte before is no range's end.
                    assert!(r.iter().all(|(d, a, l)| d != c || a + l != at));
                }
                set
            };
            assert_eq!([bytes(&ranges[0]), bytes(&ranges[1])], sets);
            let left = bytes(&ranges[0].minus(&ranges[1]));
            for c in 0..2 {
                for i in 0..64 {
                    assert_eq!(left[c][i], sets[0][c][i] && !sets[1][c][i]);
                }
            }
            let all: usize = sets[0].iter().flatten().filter(|&&b| b).count();
            assert_eq!(ranges[0].bytes(), all as u64);
        }
    }
}
