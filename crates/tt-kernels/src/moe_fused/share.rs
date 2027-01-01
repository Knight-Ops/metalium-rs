//! Pages of one expert on neighbouring units: the first reads its weights from GDDR, each next one copies them
//! from the unit before it.
//!
//! An expert's pages are consecutive, and so are the units that run them ([`super::page_unit`]). Which pages
//! share an expert is known only on the card ([`crate::route::jobs::shared_pages`]): a page whose expert is the
//! page's before it reads nothing from GDDR (`record::GATHER_INDEXED`'s skip) and copies, any other reads its
//! own and steps over the copies (`op::SKIP_IF`).

use tt_isa::dataflow::{Action, Stream};
use tt_isa::dm::words;

use crate::between_units::{copy_from, At, CreditSlot};
use crate::channel::Channel;
use crate::job::Entry;
use crate::probe::Probe;

/// The pages in a row that share reads, on as many neighbouring units: four layers of Qwen4 spend 4,118 us an op with
/// eight, 4,171 with four and 4,339 with two, 4,419 with none (`1798834247`, `1798833973`, `1798834120`,
/// `1798833845`).
pub(crate) const SHARED: usize = 8;

/// A unit's count of the blocks the unit before it holds in L1, and of its own that the unit after it is done
/// with.
const READY: CreditSlot = CreditSlot::new(0);
const FREED: CreditSlot = CreditSlot::new(1);

/// What a gate does to every copy: two faults that must show in the results, and a delay that must not.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyFault {
    /// It reads the unit after, not the one before.
    WrongUnit,
    /// It does not wait for the unit before to hold the block.
    BeforeReady,
    /// It is taken long after: that unit's next block must still wait for it.
    Late,
}

static FAULT: Probe<CopyFault> = Probe::unset();

/// Every copy with `fault` from here on, or as it is (`None`, the default).
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_page_copies(fault: Option<CopyFault>) {
    FAULT.set(fault);
}

/// Times a late copy is taken before the one that counts.
const LATE: usize = 8;

/// What a page's unit shares with the units beside it, as the lists of its blocks of weights are made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PageShare {
    page: usize,
    /// The unit whose page is the one before, where the two may have one expert.
    before: Option<At>,
    /// The unit whose page is the one after, likewise, where there is such a page.
    after: Option<At>,
    /// The blocks the unit has held so far, and those of them the unit after it is to be done with.
    held: u32,
    lent: u32,
}

impl PageShare {
    /// Of page `p` of `pages`, each of `blocks` blocks of weights, a page a unit of `tiles` a round; with nobody
    /// where `tiles` is empty.
    pub(super) fn of(p: usize, pages: usize, blocks: usize, tiles: &[At]) -> PageShare {
        let units = tiles.len();
        if units == 0 {
            return PageShare {
                page: p,
                ..PageShare::default()
            };
        }
        let tile = |p: usize| tiles[super::page_unit(p, units)];
        let last = (p + 1) % SHARED == 0;
        let held = (p / units * blocks) as u32;
        PageShare {
            page: p,
            before: (p % SHARED != 0).then(|| tile(p - 1)),
            after: (!last && p + 1 < pages).then(|| tile(p + 1)),
            held,
            lent: if last { 0 } else { held },
        }
    }

    pub(super) fn page(&self) -> usize {
        self.page
    }

    /// Waits until the unit after is done with every block lent to it: before anything is written over the last.
    pub(super) fn released(&self) -> Option<Entry> {
        (self.lent > 0).then(|| FREED.wait(self.lent))
    }

    /// The next block's weights to `bytes` at `at`: `gather`, which reads them unless the page before has the
    /// same expert, then a copy of that page's, unless the word at `alone` says that it has another.
    pub(super) fn reads(
        &mut self,
        gather: Vec<Entry>,
        alone: u32,
        (at, bytes): (u32, u32),
    ) -> Vec<Entry> {
        self.held += 1;
        let mut reads = gather;
        if let Some(before) = self.before {
            let fault = FAULT.get();
            if fault != Some(CopyFault::BeforeReady) {
                reads.push(READY.wait(self.held));
            }
            let from = match (fault, self.after) {
                (Some(CopyFault::WrongUnit), Some(after)) => after,
                _ => before,
            };
            let skip = words::SkipIf {
                at: alone,
                bound: 1,
            };
            reads.push(skip.encode());
            let times = if fault == Some(CopyFault::Late) {
                LATE
            } else {
                1
            };
            (0..times).for_each(|_| reads.extend(copy_from(from, at, at, bytes)));
            // Ends the skip, and waits for nothing: the chunk has its room already.
            reads.push(Channel::local(0, Stream::Input, 1).credit(Action::Reserve));
            reads.push(FREED.add(before, 1));
        }
        if let Some(after) = self.after {
            reads.push(READY.add(after, 1));
            self.lent += 1;
        }
        reads
    }

    /// The credit words of the unit at `at` back to zero, after the last of its blocks.
    pub(super) fn restore(&self, at: At) -> Vec<Entry> {
        let mut entries = Vec::new();
        if self.before.is_some() {
            entries.push(READY.take(at, self.held));
        }
        entries.extend(self.released());
        if self.lent > 0 {
            entries.push(FREED.take(at, self.lent));
        }
        entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_isa::dm::op;

    /// Every credit one unit gives is waited for and taken back by the unit it is given to, whatever the last round
    /// holds: each word ends at zero.
    #[test]
    fn the_credit_words_end_at_zero() {
        const BLOCKS: usize = 3;
        let tiles: Vec<At> = (0..8).map(|x| (x, 0)).collect();
        for pages in 8..35 {
            let mut words = std::collections::HashMap::<(u32, u32), i64>::new();
            for p in 0..pages {
                let at = tiles[super::super::page_unit(p, tiles.len())];
                let mut share = PageShare::of(p, pages, BLOCKS, &tiles);
                let mut list = Vec::new();
                for _ in 0..BLOCKS {
                    list.extend(share.released());
                    list.extend(share.reads(Vec::new(), 0x2_0000, (0x3_0000, 40_000)));
                }
                if p + tiles.len() >= pages {
                    list.extend(share.restore(at));
                }
                for c in list.iter().filter_map(words::Credit::of) {
                    *words.entry((c.x, c.addr)).or_default() += i64::from(c.value as i32);
                }
            }
            assert!(words.values().all(|&n| n == 0), "{pages} pages: {words:?}");
        }
    }

    /// Under a skip the mover takes nothing but the copies until the entry that ends it.
    #[test]
    fn only_copies_are_stepped_over() {
        let tiles: Vec<At> = (0..8).map(|x| (x, 0)).collect();
        let mut share = PageShare::of(1, 8, 1, &tiles);
        let list = share.reads(Vec::new(), 0x2_0000, (0x3_0000, 40_000));
        let from = list
            .iter()
            .position(|e| e[0] == op::SKIP_IF)
            .expect("a skip");
        let end = list.iter().position(|e| e[0] == op::CB).expect("its end");
        assert_eq!(end - from - 1, 3, "40,000 bytes are three requests");
        assert!(list[from + 1..end]
            .iter()
            .all(|e| tt_isa::dm::skippable(e[0])));
    }
}
