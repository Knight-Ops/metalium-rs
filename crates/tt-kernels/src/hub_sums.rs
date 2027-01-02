//! Sums over the units of one op, of a few rows, made while it runs: each unit that holds a part
//! sends it to a hub, a hub adds one sum's parts up, and every part's unit gets every sum.
//!
//! The hubs are units of their own ([`Crew`]), beside the parts' and a root that gathers the hubs'
//! results and multicasts them: no unit then waits for work of its own that waits for it, and a part
//! reads its next operands while its sums are made. What goes between units is half a tile, its first
//! [`HALF_ROWS`](crate::sandwich::HALF_ROWS) rows.
//!
//! **The words** ([`CreditSlot`]s), all left at zero:
//!
//! - [`OPEN`]: a unit's slots are this op's only once it has started the op, so each hub tells the root
//!   that it has, and the root tells the parts when all have. The parts' own slots are written only
//!   after their sums have come from them.
//! - [`ARRIVED`], at a hub: the parts that have sent theirs.
//! - [`MADE`], at the root: the sums that have come, over all rounds.
//! - [`READY`], at the parts: the rounds whose sums are there.

use std::ops::Range;

use tt_isa::dataflow::Action;
use tt_isa::isa::Instruction;
use tt_isa::l1::SLOT_DATA;

use crate::between_units::{copy_to, multicast, At, CreditSlot, Rect};
use crate::code::Programs;
use crate::job::{slot, Entry};
use crate::memo::KeptPrograms;
use crate::sandwich::{sums_of_halves, HALF_BYTES};
use crate::sfpu::reduce::{self, LayoutKey};
use crate::tile_op::multicast::transfer;
use crate::tile_op::reuse::{FREED_B, READY as FIRST, READY_B};

const OPEN: CreditSlot = FIRST;
const READY: CreditSlot = READY_B;
const ARRIVED: CreditSlot = FREED_B[0];
const MADE: CreditSlot = FREED_B[1];

/// The units of an op that sums over its parts.
pub(crate) struct Crew<'a> {
    pub(crate) parts: &'a [At],
    /// A unit a sum.
    pub(crate) hubs: &'a [At],
    pub(crate) root: At,
    /// The parts' units as rectangles.
    rects: Vec<Rect>,
}

/// Where the sums lie in L1, on every unit alike.
#[derive(Clone, Copy)]
pub(crate) struct SumSlots {
    /// At a hub, the parts of its sum, two a slot.
    pub(crate) arrived: u32,
    /// At a hub, its sum.
    pub(crate) made: u32,
    /// At the root, every sum, a slot each.
    pub(crate) gathered: u32,
    /// At the parts, every sum, a slot each.
    pub(crate) sums: u32,
}

impl<'a> Crew<'a> {
    /// `parts` parts, a hub for each of `sums` sums and the root on the first of `tiles`. `None` where
    /// they are fewer.
    pub(crate) fn of(tiles: &'a [At], parts: usize, sums: usize) -> Option<Self> {
        let (of_parts, rest) = tiles.split_at_checked(parts)?;
        let (of_hubs, rest) = rest.split_at_checked(sums)?;
        Some(Crew {
            parts: of_parts,
            hubs: of_hubs,
            root: *rest.first()?,
            rects: crate::residency::rectangles(of_parts),
        })
    }

    /// The units it takes, in the order of its parts, its hubs and the root.
    pub(crate) fn units(&self) -> usize {
        self.parts.len() + self.hubs.len() + 1
    }

    fn all_hubs(&self) -> u32 {
        self.hubs.len() as u32
    }

    /// What a hub's reads start with, so that it says it has started ahead of its sum.
    pub(crate) fn starts() -> [Entry; 2] {
        [Action::Reserve, Action::Push].map(transfer)
    }

    /// What a hub's writes start with.
    pub(crate) fn hub_open(&self) -> [Entry; 3] {
        [
            transfer(Action::Wait),
            OPEN.add(self.root, 1),
            transfer(Action::Pop),
        ]
    }

    /// What the root's writes start with.
    pub(crate) fn root_open(&self) -> Vec<Entry> {
        let mut entries = vec![transfer(Action::Wait), OPEN.wait(self.all_hubs())];
        entries.extend(self.rects.iter().map(|&rect| OPEN.show(rect)));
        entries.push(transfer(Action::Pop));
        entries
    }

    /// Part `p`'s halves of sums `sums`, a slot each from `from`, to their hubs.
    pub(crate) fn send(
        &self,
        p: usize,
        sums: &Range<usize>,
        from: u32,
        at: &SumSlots,
    ) -> Vec<Entry> {
        let to = slot(at.arrived, p / 2) + SLOT_DATA + (p % 2) as u32 * HALF_BYTES;
        let hubs = &self.hubs[sums.clone()];
        let mut entries = vec![OPEN.wait(self.all_hubs())];
        for (i, &hub) in hubs.iter().enumerate() {
            entries.extend(copy_to(hub, slot(from, i) + SLOT_DATA, to, HALF_BYTES));
        }
        // Each waits for what was sent before it.
        entries.extend(hubs.iter().map(|&hub| ARRIVED.add(hub, 1)));
        entries
    }

    /// A hub's wait for its parts.
    pub(crate) fn arrived(&self) -> Entry {
        ARRIVED.wait(self.parts.len() as u32)
    }

    /// Hub `hub`'s sum to the root, and its word back to zero.
    pub(crate) fn hand_in(&self, hub: usize, at: &SumSlots) -> Vec<Entry> {
        let (from, to) = (at.made + SLOT_DATA, slot(at.gathered, hub) + SLOT_DATA);
        let mut entries: Vec<Entry> = copy_to(self.root, from, to, HALF_BYTES).collect();
        entries.push(MADE.add(self.root, 1));
        entries.push(self.hub_done(hub));
        entries
    }

    /// Hub `hub`'s word back to zero: all that is left to one whose sum goes to no part.
    pub(crate) fn hub_done(&self, hub: usize) -> Entry {
        ARRIVED.take(self.hubs[hub], self.parts.len() as u32)
    }

    /// The root's round of the sums `sums`, those before them having gone out: to every part, one
    /// multicast a rectangle from the first sum to the last, so one reservation and one wait.
    pub(crate) fn hand_out(&self, sums: &Range<usize>, at: &SumSlots) -> Vec<Entry> {
        let mut entries = vec![MADE.wait(sums.end as u32)];
        let [from, to] = [at.gathered, at.sums].map(|at| slot(at, sums.start) + SLOT_DATA);
        let bytes = slot(0, sums.len() - 1) + HALF_BYTES;
        let send = |&rect| multicast(rect, from, to + skew(), bytes);
        entries.extend(self.rects.iter().map(send));
        entries.push(READY.add(self.root, 1));
        entries.extend(self.rects.iter().map(|&rect| READY.show(rect)));
        entries
    }

    /// A part's wait for the sums of round `round`.
    pub(crate) fn ready(round: u32) -> Entry {
        READY.wait(round + 1)
    }

    /// Part `p`'s words back to zero after `rounds` rounds.
    pub(crate) fn part_done(&self, p: usize, rounds: u32) -> [Entry; 2] {
        let me = self.parts[p];
        [OPEN.take(me, self.all_hubs()), READY.take(me, rounds)]
    }

    /// The root's words back to zero after `rounds` rounds of `sums` sums in all.
    pub(crate) fn root_done(&self, sums: usize, rounds: u32) -> [Entry; 3] {
        [
            OPEN.take(self.root, self.all_hubs()),
            READY.take(self.root, rounds),
            MADE.take(self.root, sums as u32),
        ]
    }
}

/// The sum of `parts` halves, of the first `rows` rows.
fn sum_programs(parts: usize, rows: u32, layout: &reduce::Layout) -> Programs {
    static KEPT: KeptPrograms<(usize, u32, LayoutKey), Programs> =
        KeptPrograms::new("sums of halves programs");
    KEPT.get_or_build((parts, rows, layout.key()), layout, |keep, k, layout| {
        let inputs: Vec<Vec<Instruction>> = sums_of_halves(k.0, k.1);
        keep.programs(reduce::roles_code(layout, &inputs, &[]))
    })
}

/// A tile's first `rows` rows as they are: a sum of one part.
pub(crate) fn copy_programs(rows: u32, layout: &reduce::Layout) -> Programs {
    sum_programs(1, rows, layout)
}

/// A gate's negative control: every sum lands 16 bytes past where the parts take it.
static MISROUTE: crate::probe::Switch = crate::probe::Switch::off();

/// Whether sums land 16 bytes past their slots (a gate's negative control). Read as an op is built.
#[cfg(any(test, feature = "test-probes"))]
pub(crate) fn probe_misroute(on: bool) {
    MISROUTE.set(on);
}

fn skew() -> u32 {
    16 * u32::from(MISROUTE.on())
}

#[cfg(any(test, feature = "test-probes"))]
pub(crate) mod meter;
