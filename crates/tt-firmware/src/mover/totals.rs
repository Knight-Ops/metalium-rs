//! A profile image's sums of cycles: the movers' waits, those for room under the in-flight cap, and
//! RISCV B's between two barriers (`dm::b_totals`).

use super::barrier_stamps::{barrier_meets_window, SPLIT_CLOCKS};
use super::op_kinds::{op_kind, KIND_USE};
use super::stamps::{trace, trace_word, STAMPS, TRACE_BARRIERS};
use super::{rd, wall_clock, wr, IS_NC, TXN};
use crate::{GATHER_PROBE, M};
use tt_firmware::{noc, publish, LocalCell};
use tt_isa::dm;
use tt_isa::dm::trace_mode::TraceFlags;
use tt_isa::noc::niu::Niu;

/// The clock NC's waits are timed from, in a profile image (`tt_isa::dataflow::NC_WAITS`); 0
/// otherwise, and on B.
#[inline(always)]
pub(super) fn nc_clock() -> u32 {
    if STAMPS && IS_NC {
        wall_clock()
    } else {
        0
    }
}

/// Add the cycles since `since` ([`nc_clock`]) to NC's total for `what`, in a profile image.
#[inline(always)]
pub(super) fn nc_waited(what: tt_isa::dataflow::NcWait, since: u32) {
    if STAMPS && IS_NC {
        add_wait(what, since);
    }
}

/// Add the cycles since `since` to the total for `what` at `tt_isa::dataflow::NC_WAITS`.
#[inline(always)]
fn add_wait(what: tt_isa::dataflow::NcWait, since: u32) {
    add_cycles(what, wall_clock().wrapping_sub(since));
}

/// Add `cycles` to the total for `what` at `tt_isa::dataflow::NC_WAITS`: once in the image, called
/// with the wait's clocks already read.
#[inline(never)]
pub(super) fn add_cycles(what: tt_isa::dataflow::NcWait, cycles: u32) {
    let at = tt_isa::dataflow::NC_WAITS + what as u64 * 4;
    wr(at, rd(at).wrapping_add(cycles));
}

/// After a list: if any of its requests waited for room under the in-flight
/// cap, add them where the host reads them (`M.at(dm::THROTTLE_STALLS)`,
/// `THROTTLE_CYCLES`) and, in a traced list, record one `THROTTLE` event with
/// the cycles. `seen` is what was published last. One compare per list when
/// nothing waited.
pub(super) fn publish_stalls(seen: &mut noc::Stalls, traced: bool) {
    let now = noc::stalls();
    if now.count != seen.count {
        stalled(*seen, now, traced);
        *seen = now;
    }
}

#[cold]
#[inline(never)]
fn stalled(seen: noc::Stalls, now: noc::Stalls, traced: bool) {
    use tt_isa::mailbox::trace as ev;
    let cycles = now.cycles.wrapping_sub(seen.cycles);
    wr(
        M.at(dm::THROTTLE_STALLS),
        rd(M.at(dm::THROTTLE_STALLS)).wrapping_add(now.count.wrapping_sub(seen.count)),
    );
    wr(
        M.at(dm::THROTTLE_CYCLES),
        rd(M.at(dm::THROTTLE_CYCLES)).wrapping_add(cycles),
    );
    trace(traced, ev::THROTTLE, cycles.min(ev::DETAIL_MAX));
}

/// RISCV B's sums since its last barrier (`dm::b_totals`), in a `profile` image: kept whether or not
/// the window is open, so a row never holds another op's. In local data RAM, set by [`totals_begin`]
/// before a row is written.
pub(super) struct Totals {
    sums: [LocalCell<u32>; dm::b_totals::COUNT],
    /// `noc::room(TXN)` at the last barrier.
    room: LocalCell<u32>,
    released: LocalCell<u32>,
    /// The cycles of `sums` added since the last barrier, by [`spent`], [`spent_at`] and
    /// [`entry_spent`]: with the room and register waits, what an entry's own time leaves out
    /// ([`inside`]).
    counted: LocalCell<u32>,
}
#[link_section = ".local"]
pub(super) static TOTALS: Totals = Totals {
    sums: [const { LocalCell::new(0) }; dm::b_totals::COUNT],
    room: LocalCell::new(0),
    released: LocalCell::new(0),
    counted: LocalCell::new(0),
};

impl Totals {
    /// Add `n` to sum `what`.
    #[inline(always)]
    pub(super) fn add(&self, what: usize, n: u32) {
        let sum = &self.sums[what];
        sum.set(sum.get().wrapping_add(n));
    }

    /// Add `cycles` to sum `what`, counted as time an entry's own leaves out.
    #[inline(always)]
    fn spend(&self, what: usize, cycles: u32) {
        self.add(what, cycles);
        self.counted.set(self.counted.get().wrapping_add(cycles));
    }
}

pub(super) const TOTALS_BUILT: bool = STAMPS && !IS_NC && !GATHER_PROBE;

/// The clock a sum is taken from ([`spent`]); 0 where none is kept.
#[inline(always)]
pub(super) fn since_now() -> u32 {
    if TOTALS_BUILT {
        wall_clock()
    } else {
        0
    }
}

/// Add the cycles since `since` ([`since_now`]) to `what`.
#[inline(always)]
pub(super) fn spent(what: dm::b_totals::What, since: u32) {
    if TOTALS_BUILT {
        TOTALS.spend(what as usize, wall_clock().wrapping_sub(since));
    }
}

/// [`spent`] where a call does not matter, or the sum is chosen as the mover runs: one copy of the
/// addition, not one a place (the image has few bytes left).
#[inline(never)]
pub(super) fn spent_at(what: usize, since: u32) {
    if TOTALS_BUILT {
        TOTALS.spend(what, wall_clock().wrapping_sub(since));
    }
}

/// Wait for this mover's moves, as `noc::wait` does, the wait counted as B's. Not for an entry the
/// `OPS` mode stamps, whose stamps hold its wait.
#[inline(always)]
pub(super) fn land() {
    if TOTALS_BUILT {
        land_counted();
    } else {
        noc::wait(TXN);
    }
}

#[cold]
#[inline(never)]
fn land_counted() {
    let since = wall_clock();
    if noc::outstanding(Niu::Noc0, TXN) != 0 {
        noc::wait(TXN);
        spent(dm::b_totals::What::Land, since);
    }
}

/// B's waits for room for its own reads, since `reset`.
fn room() -> u32 {
    #[cfg(feature = "profile")]
    return noc::room(TXN);
    #[cfg(not(feature = "profile"))]
    0
}

/// B's waits for a busy command register with its own reads, since the last barrier. The few in a
/// fetch of the trace are here and in the fetch's stamps both.
#[inline(always)]
fn register() -> u32 {
    #[cfg(feature = "profile")]
    return noc::register(TXN);
    #[cfg(not(feature = "profile"))]
    0
}

/// Every cycle the sums hold since the last barrier, the waits for room and for the command register
/// included: what an entry's own time leaves out ([`entry_spent`]).
#[inline(always)]
fn inside() -> u32 {
    TOTALS
        .counted
        .get()
        .wrapping_add(room())
        .wrapping_add(register())
}

/// An entry's clock and [`inside`] as it begins, for [`entry_spent`]. Out of line, as that is: the
/// list loop carries a call, not the meter.
#[cold]
#[inline(never)]
pub(super) fn entry_begin() -> (u32, u32) {
    (wall_clock(), inside())
}

/// The entry headed by `op` that began at `begun` ([`entry_begin`]) is done: its own time, less
/// what the sums count inside it, added to its sum (`dm::b_totals::of_entry`), or to none.
#[cold]
#[inline(never)]
pub(super) fn entry_spent(op: u32, begun: (u32, u32)) {
    let now = wall_clock();
    let own = now
        .wrapping_sub(begun.0)
        .wrapping_sub(inside().wrapping_sub(begun.1));
    let sum = usize::from(op_kind(op) & KIND_USE).wrapping_sub(1);
    if sum < TOTALS.sums.len() {
        TOTALS.spend(sum, own);
    }
}

/// The sums start again: a replay begins, or a barrier released B.
#[cold]
#[inline(never)]
pub(super) fn totals_begin() {
    let (room, released) = (room(), wall_clock());
    for sum in &TOTALS.sums {
        sum.set(0);
    }
    TOTALS.room.set(room);
    TOTALS.released.set(released);
    TOTALS.counted.set(0);
    #[cfg(feature = "profile")]
    {
        totals_restart();
    }
}

/// B reached the `BARRIER` entry `head`: its row, if the host asked for rows and the barrier meets the
/// window ([`barrier_meets_window`]).
#[cold]
#[inline(never)]
pub(super) fn totals_row(head: &[u32; 8]) {
    use dm::b_totals as bt;
    if !trace_word().contains(TraceFlags::TOTALS) || !barrier_meets_window(head) {
        return;
    }
    let arrived = wall_clock();
    // The host zeroes the header when it reads the rows.
    publish();
    let used = rd(dm::BATCH_LOG);
    if used >= bt::ROWS {
        wr(dm::BATCH_LOG + 4, rd(dm::BATCH_LOG + 4) + 1);
    } else {
        TOTALS.sums[bt::What::Room as usize].set(room().wrapping_sub(TOTALS.room.get()));
        TOTALS.sums[bt::What::Register as usize].set(register());
        let sat_out = if head[4] == 1 { bt::SAT_OUT } else { 0 };
        let at = bt::row(used);
        wr(at, TRACE_BARRIERS.get() | sat_out);
        wr(at + 4, TOTALS.released.get());
        row_arrived(at, arrived);
        for (k, sum) in TOTALS.sums.iter().enumerate() {
            wr(at + 12 + 4 * k as u64, sum.get());
        }
        wr(dm::BATCH_LOG, used + 1);
    }
    publish();
}

/// [`totals_begin`]'s restart of what the sums do not hold: the command register's waits, and the
/// deferred wait's clocks.
#[cfg(feature = "profile")]
#[inline(always)]
fn totals_restart() {
    noc::clear_register(TXN);
    SPLIT_CLOCKS[0].set(0);
    SPLIT_CLOCKS[1].set(0);
}

/// [`totals_row`]'s arrival clock, and the deferred wait's clocks after the sums
/// ([`dm::b_totals::WAITED`]).
#[inline(always)]
fn row_arrived(at: u64, arrived: u32) {
    use dm::b_totals as bt;
    wr(at + 8, arrived);
    let [from, to] = &SPLIT_CLOCKS;
    wr(at + 4 * u64::from(bt::WAITED), from.get());
    wr(at + 4 * u64::from(bt::WAITED) + 4, to.get());
}
