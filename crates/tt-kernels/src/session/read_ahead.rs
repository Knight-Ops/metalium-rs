//! A product's weights read ahead of it in a capture: which of its lists go back in their units' streams, and how
//! far.

use std::ops::Range;
use std::sync::atomic::Ordering;
use tt_isa::dm::record::{Gather, GatherOp};
use tt_isa::dm::words::Barrier;

use super::probes::PROBE_BUSY_TOPS;
use crate::trace;

/// What is read ahead for the product being queued in a capture; empty between two of them.
#[derive(Default)]
pub(super) struct ReadAhead {
    /// The barrier each idle unit's `PREFETCH` list waits for, by unit.
    anchors: Vec<Option<u32>>,
    /// Between where the `BUSY_PREFETCH` lists of the product's own units go, if it has any.
    busy: Option<BusyAnchors>,
    /// Those queued so far (unit, entries).
    moves: Vec<(usize, Range<usize>)>,
    /// The `PREFETCH` lists queued, which the op's record keeps as read ahead
    /// ([`trace::OpRecord::ahead`]).
    lists: Vec<(usize, Range<usize>)>,
    /// The barriers those lists wait for (unit, relative target): [`trace::OpRecord::ahead_waits`].
    waits: Vec<(usize, u32)>,
}

/// Each unit's stream length after the last weight-streaming product, and after its own anchor
/// ([`super::PrefetchAnchor`]): its `BUSY_PREFETCH` list moves between the two.
pub(super) struct BusyAnchors {
    pub(super) last: Vec<usize>,
    pub(super) own: Vec<usize>,
}

impl ReadAhead {
    /// The product queued next reads ahead past these.
    pub(super) fn begin(&mut self, anchors: Vec<Option<u32>>, busy: Option<BusyAnchors>) {
        self.anchors = anchors;
        self.busy = busy;
    }

    /// That product is queued, or refused.
    pub(super) fn end(&mut self) {
        self.anchors = Vec::new();
        self.busy = None;
        self.moves.clear();
    }

    /// Whether the product has `PREFETCH` lists.
    pub(super) fn is_prefetching(&self) -> bool {
        !self.anchors.is_empty()
    }

    /// Whether the product has `BUSY_PREFETCH` lists.
    pub(super) fn is_busy(&self) -> bool {
        self.busy.is_some()
    }

    /// The barrier unit `u`'s `PREFETCH` list waits for, relative to the capture's first.
    pub(super) fn anchor(&self, u: usize) -> u32 {
        self.anchors[u].expect("a prefetching unit's anchor")
    }

    /// Unit `u`'s `PREFETCH` list lies at `entries` of its stream, behind a wait for `anchor`.
    pub(super) fn note_list(&mut self, u: usize, entries: Range<usize>, anchor: u32) {
        self.waits.push((u, anchor));
        self.lists.push((u, entries));
    }

    /// Unit `u`'s `BUSY_PREFETCH` list lies at `entries` of its stream, to be moved with
    /// [`ReadAhead::move_busy`].
    pub(super) fn note_busy(&mut self, u: usize, entries: Range<usize>) {
        self.moves.push((u, entries));
    }

    /// The `PREFETCH` lists queued, for the op's record.
    pub(super) fn take_lists(&mut self) -> Vec<(usize, Range<usize>)> {
        std::mem::take(&mut self.lists)
    }

    /// The barriers those lists wait for, for the op's record.
    pub(super) fn take_waits(&mut self) -> Vec<(usize, u32)> {
        std::mem::take(&mut self.waits)
    }

    /// Each unit's `BUSY_PREFETCH` list, queued with the product `capture` recorded last, moved back
    /// in its stream to just after the last weight-streaming product, or as far towards its own anchor
    /// as the ops between leave its ring alone ([`busy_start`]): a replay reads that `B` under the ops
    /// between. `early`, the units' tiles under [`Session::set_read_ahead_early`], moves it before its
    /// unit's arrival there too.
    ///
    /// [`Session::set_read_ahead_early`]: super::Session::set_read_ahead_early
    pub(super) fn move_busy(&mut self, capture: &mut trace::Capture, early: Option<&[(u8, u8)]>) {
        let Some(busy) = &self.busy else {
            return;
        };
        for (u, block) in std::mem::take(&mut self.moves) {
            let len = block.len();
            let mut to = busy_start(capture, u, &block, busy.own[u], busy.last[u]);
            if let Some(coords) = early {
                let list = &capture.units[u].stream[block.clone()];
                to = early_start(capture, u, list, to, coords);
            }
            capture.move_block(u, block, to);
            let op = capture.ops.last_mut().expect("the op just recorded");
            op.ahead.push((u, to..to + len));
        }
    }
}

/// Where unit `u`'s `BUSY_PREFETCH` list `block` moves to in `capture`: `last`, the unit's stream
/// length after the last weight-streaming product (the product's plan checked that every op on
/// the unit since planned `DATA` below the ring the list reads into), or, with an older own
/// anchor `own` ([`PrefetchAnchor::Own`]), the earliest op boundary from `own` on after which
/// every op on the unit did too: an op whose layout is unknown or reaches the ring keeps the list
/// after it.
///
/// [`PrefetchAnchor::Own`]: super::PrefetchAnchor::Own
fn busy_start(
    capture: &trace::Capture,
    u: usize,
    block: &Range<usize>,
    own: usize,
    last: usize,
) -> usize {
    if own >= last {
        return last;
    }
    if PROBE_BUSY_TOPS.load(Ordering::Relaxed) {
        return own;
    }
    // The ring's first slot, from the list's own `GATHER` records.
    let Some(b_at) = capture.units[u].stream[block.clone()]
        .iter()
        .filter_map(Gather::of)
        .filter(|g| g.op == GatherOp::Gather)
        .map(|g| u64::from(g.b_at))
        .min()
    else {
        return last;
    };
    capture
        .ops
        .iter()
        .filter(|op| {
            let r = &op.entries[u];
            r.start < r.end && r.start >= own && r.end <= last
        })
        .filter(|op| op.l1_top == 0 || op.l1_top > b_at)
        .map(|op| op.entries[u].end)
        .fold(own, usize::max)
}

/// Where unit `u`'s list read ahead, `list` (its entries), bound for `to` in its stream, goes under
/// [`Session::set_read_ahead_early`]: to just before the unit's arrival at the barrier of the op
/// that ends at `to`, if that is the entry before `to` and no other unit of that op touches the L1
/// the list's reads land in (`barriers::landing`, `barriers::others_touch_l1`); otherwise `to`.
fn early_start(
    capture: &trace::Capture,
    u: usize,
    list: &[[u32; 8]],
    to: usize,
    coords: &[(u8, u8)],
) -> usize {
    let stream = &capture.units[u].stream;
    // An arrival, not a wait for a barrier the unit sat out.
    let arrives = |&at: &usize| Barrier::of(&stream[at]).is_some_and(Barrier::arrives);
    let Some(at) = to.checked_sub(1).filter(arrives) else {
        return to;
    };
    let Some(k) = capture
        .ops
        .iter()
        .position(|op| op.entries[u].start < to && op.entries[u].end == to)
    else {
        return to;
    };
    let Some(ring) = crate::barriers::landing(list) else {
        return to;
    };
    if crate::barriers::others_touch_l1(capture, k, u, ring.clone(), coords) {
        return to;
    }
    at
}
