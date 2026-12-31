//! A profile image's stamps: events through the tile's timestamper for entries, waits and bytes read,
//! and the scope and window they are stamped in. Compiled out without the `profile` feature.

use super::barrier::settle_end;
use super::op_kinds::{op_kind, KIND_CREDIT, KIND_STAMPED};
use super::totals::{totals_begin, TOTALS_BUILT};
use super::{rd, wr, IS_NC};
use crate::M;
use tt_firmware::{noc, LocalCell};
use tt_isa::dm::trace_mode::{TraceFlags, TraceWord};
use tt_isa::dm::{self, op, MoverError};

/// Record `event` through the tile's timestamper, if this list is traced
/// (`M.at(dm::TRACE)`). One 128-bit event per store, so the mover's events and the
/// role runners' share one stream without interleaving.
pub(super) fn trace(on: bool, event: u32, detail: u32) {
    use tt_isa::mailbox::trace as ev;
    use tt_isa::tensix::timestamper as ts;
    if STAMPS && on {
        wr(
            ts::TIMESTAMP,
            ts::event_128(ev::token_with(ev::MOVER, event, detail)),
        );
    }
}

/// `dm::entry_detail` of the entry whose words 0 to 3 are given.
#[inline(always)]
pub(super) fn entry_detail(op: u32, w1: u32, w2: u32, w3: u32) -> u32 {
    dm::entry_detail(&[op, w1, w2, w3, 0, 0, 0, 0])
}

/// No entry's detail (`dm::entry_detail`): the entry is not stamped ([`entry_stamp`]).
pub(super) const UNSTAMPED: u32 = u32::MAX;

/// Stamp the begin of the list entry `head`, if the list's [`trace_word`], `word`, and the window
/// say so: its detail, which its end is stamped with, or [`UNSTAMPED`].
#[inline(always)]
pub(super) fn entry_stamp(word: TraceWord, head: &[u32; 8]) -> u32 {
    if STAMPS && word.mode() != 0 {
        // By value: an entry whose address is taken would be kept in memory for every list.
        entry_stamp_now(word, head[0], head[1], head[2], head[3])
    } else {
        UNSTAMPED
    }
}

/// [`entry_stamp`] in a traced list, once in the image for the list's loop and `list::run_loop`'s.
#[cold]
#[inline(never)]
fn entry_stamp_now(word: TraceWord, op: u32, w1: u32, w2: u32, w3: u32) -> u32 {
    if stamps_entry(word, op) {
        entry_begun(entry_detail(op, w1, w2, w3))
    } else {
        UNSTAMPED
    }
}

/// Stamp the begin of an entry of this `detail`, which it returns.
#[inline(always)]
pub(super) fn entry_begun(detail: u32) -> u32 {
    trace(true, tt_isa::mailbox::trace::ENTRY_BEGIN, detail);
    detail
}

/// Whether an entry headed by `op` is stamped under the trace word `word`, a mode set in it.
/// `trace_mode::LISTS` leaves the reads out, so they keep the untraced paths; `trace_mode::OPS`
/// stamps only what bounds an op's phases; a window (`dm::TRACE_WINDOW`) only the ops within it.
#[inline(always)]
pub(super) fn stamps_entry(word: TraceWord, op: u32) -> bool {
    let mode = word.mode();
    let stamped = if mode == dm::trace_mode::OPS {
        let credits = word.contains(TraceFlags::CREDITS);
        op_kind(op) & (KIND_STAMPED | if credits { KIND_CREDIT } else { 0 }) != 0
    } else {
        op != op::PAIR_CALL && !(mode == dm::trace_mode::LISTS && op == op::READ)
    };
    stamped && window_open(op == op::BARRIER)
}

/// What [`noc::read_bytes`] had counted at RISCV B's last `READ_BYTES` mark ([`read_mark`]),
/// less what did not fit the mark's detail. In local data RAM, set before the first list.
#[link_section = ".local"]
pub(super) static READ_MARKED: LocalCell<u32> = LocalCell::new(0);

/// RISCV B's `READ_BYTES` mark (`tt_isa::mailbox::trace::READ_BYTES`): the GDDR bytes it issued
/// since its last mark, stamped when `stamp`. Taken whenever a list is traced, stamped or not, so a
/// stamped mark counts from the mark before it, which the host times by that mark's stamp or, if it
/// was not stamped, leaves out. Nothing on NC; compiled out in an image without stamps.
#[inline(always)]
pub(super) fn read_mark(stamp: bool) {
    if STAMPS && !IS_NC {
        read_mark_now(stamp);
    }
}

/// [`read_mark`]'s work: cold, so the code it adds stays out of the paths a read runs (marks in
/// the list loop cost tile-sized plain reads ~4%, `gddr_readers_by_channel`).
#[cold]
#[inline(never)]
fn read_mark_now(stamp: bool) {
    use tt_isa::mailbox::trace as ev;
    if trace_mode() != 0 {
        let marked = READ_MARKED.get();
        let units =
            (noc::read_bytes().wrapping_sub(marked) >> ev::READ_UNIT_SHIFT).min(ev::DETAIL_MAX);
        READ_MARKED.set(marked.wrapping_add(units << ev::READ_UNIT_SHIFT));
        trace(stamp, ev::READ_BYTES, units);
    }
}

/// Whether this image can stamp its work at all (the `profile` feature): without it every stamp,
/// and every read of [`dm::TRACE`], is compiled out.
pub(super) const STAMPS: bool = cfg!(feature = "profile");

/// [`dm::TRACE`], its flags included, or 0 in an image that cannot stamp (no read).
pub(super) fn trace_word() -> TraceWord {
    if STAMPS {
        TraceWord::from_bits(rd(M.at(dm::TRACE)))
    } else {
        TraceWord::default()
    }
}

/// [`dm::TRACE`]'s mode (`TraceWord::mode`), or 0 in an image that cannot stamp. NC's word
/// holds at most a flag ([`TraceFlags::NC_LOG`]), so its mode is always 0.
pub(super) fn trace_mode() -> u32 {
    trace_word().mode()
}
#[link_section = ".local"]
pub(super) static TRACE_DEPTH: LocalCell<u32> = LocalCell::new(0);
// These four are in local data RAM: not in L1, where the profile image has few bytes left, and
// written at start (`run`), as nothing initialises local data RAM.
/// `BARRIER` entries the outermost traced list has run (`dm::TRACE_WINDOW`), and that list's window.
#[link_section = ".local"]
pub(super) static TRACE_BARRIERS: LocalCell<u32> = LocalCell::new(0);
#[link_section = ".local"]
pub(super) static TRACE_WINDOW: LocalCell<(u32, u32)> = LocalCell::new((0, 0));
/// A replay ([`super::replay::call`]) is running: its chunks are lists of one stamped scope, not each its own.
#[link_section = ".local"]
pub(super) static IN_CALL: LocalCell<bool> = LocalCell::new(false);

/// Begin one of B's waits that is no entry of its own, `wait`: a trace's fetch, a pair's start or its
/// wait for its writer, a prefetch wait (`dm::trace_mode::FETCH`, `PAIR_START`, `WRITER_WAIT`,
/// `PREFETCH_WAIT`). Its begin is stamped in `OPS` mode only, within the window, and the answer is
/// what [`wait_end`] takes to stamp its end. `FULL` stamps the `PAIR` entry a wait would sit inside, and its readers take no
/// entry inside another. NC never does: its stamps would interleave with B's in the tile's one
/// stream.
#[inline(always)]
pub(super) fn wait_begin(wait: u32) -> u32 {
    if STAMPS && !IS_NC {
        wait_begin_now(wait)
    } else {
        UNSTAMPED
    }
}

/// [`wait_begin`]'s work, once in the image.
#[inline(never)]
fn wait_begin_now(wait: u32) -> u32 {
    if trace_mode() == dm::trace_mode::OPS && in_window() {
        trace(true, tt_isa::mailbox::trace::ENTRY_BEGIN, wait);
        wait
    } else {
        UNSTAMPED
    }
}

/// The wait `stamped` names is over: its end stamped, if its begin was ([`wait_begin`]).
#[inline(always)]
pub(super) fn wait_end(stamped: u32) {
    trace(
        stamped != UNSTAMPED,
        tt_isa::mailbox::trace::ENTRY_END,
        stamped,
    );
}

/// Whether stamps now fall inside the scope's window (`dm::TRACE_WINDOW`): every stamp the mover
/// makes inside a scope (entries, a launch's `KICK`, a wait's `ROLES_DONE`, `THROTTLE`) obeys it, or a
/// long replay's launches alone would outrun the buffer.
#[inline(always)]
pub(super) fn in_window() -> bool {
    window_open(false)
}

/// Whether the window is open: to every stamp, or, with `barrier`, to a barrier's, which a bare op
/// keeps ([`window_bare`]). Always on NC, which the host gives no window: only a benchmark that
/// drives NC by itself has it stamp at all.
#[inline(always)]
pub(super) fn window_open(barrier: bool) -> bool {
    IS_NC || b_window_open(barrier)
}

/// [`window_open`] on B, once in the image.
#[cfg_attr(feature = "profile", inline(never))]
fn b_window_open(barrier: bool) -> bool {
    let (lo, hi) = TRACE_WINDOW.get();
    let b = TRACE_BARRIERS.get();
    hi == 0 || (lo <= b && b < hi) && (barrier || !window_bare(lo, b))
}

/// Start a stamped scope (an outermost list, or a whole replay) of `count` entries: its window
/// read, its barriers counted from zero, its begin stamped.
#[cold]
#[inline(never)]
pub(super) fn begin_trace_scope(count: u32) {
    TRACE_BARRIERS.set(0);
    if !IS_NC {
        let window = take_window(rd(M.at(dm::TRACE_WINDOW)));
        TRACE_WINDOW.set(window);
    }
    if TOTALS_BUILT {
        totals_begin();
    }
    trace(true, tt_isa::mailbox::trace::LIST_BEGIN, count);
}

/// End a stamped scope that ended in `result`: its last barrier waited for inside it, then its end
/// stamped, unless it failed.
#[cold]
#[inline(never)]
pub(super) fn end_trace_scope(
    me: (u8, u8),
    count: u32,
    result: Result<(), MoverError>,
) -> Result<(), MoverError> {
    let result = settle_end(me, result);
    if result.is_ok() {
        trace(true, tt_isa::mailbox::trace::LIST_END, count);
    }
    result
}

/// Count a traced list's `BARRIER` entry, whose words 4 and [`dm::BARRIER_STANDS_FOR`] are given,
/// among the scope's. An arrival is one of the trace's barriers; a wait stands for those the unit
/// sat out, so the window counts ops on every unit.
#[cold]
#[inline(never)]
pub(super) fn count_barrier(wait: u32, stands_for: u32) {
    let counted = if wait == 1 { stands_for } else { 1 };
    TRACE_BARRIERS.set(TRACE_BARRIERS.get() + counted);
}

/// Begin a traced list ([`super::list::run_entries_based`]): whether it is the outermost, a stamped scope of its
/// own ([`begin_trace_scope`]), whose begin is stamped with the bytes read so far.
#[cold]
#[inline(never)]
pub(super) fn list_begin(count: u32) -> bool {
    let outer = TRACE_DEPTH.get() == 0 && !IN_CALL.get();
    if outer {
        begin_trace_scope(count);
        read_mark(true);
    }
    TRACE_DEPTH.set(TRACE_DEPTH.get() + 1);
    outer
}

/// End a traced list that ended in `result`: the `outer`most's scope ([`end_trace_scope`]).
#[cold]
#[inline(never)]
pub(super) fn list_end(
    me: (u8, u8),
    outer: bool,
    count: u32,
    result: Result<(), MoverError>,
) -> Result<(), MoverError> {
    TRACE_DEPTH.set(TRACE_DEPTH.get() - 1);
    if outer {
        end_trace_scope(me, count, result)
    } else {
        result
    }
}

/// The window's flags (`dm::TRACE_WINDOW_LEAD_BARE`, `dm::TRACE_WINDOW_BARE`), read with it. In
/// local data RAM; only a `profile` image keeps them.
#[link_section = ".local"]
static TRACE_BARE: LocalCell<u32> = LocalCell::new(0);

/// A window word's `(lo, hi)`, its flags kept for [`window_bare`] (a `profile` image's). Without
/// stamps the word is read as it always was.
#[inline(always)]
fn take_window(w: u32) -> (u32, u32) {
    if !STAMPS {
        return (w & 0xFFFF, w >> 16);
    }
    let (lo, hi, flags) = dm::trace_window(w);
    TRACE_BARE.set(flags);
    (lo, hi)
}

/// Whether op `b` of the window starting at `lo` stamps its barriers alone: every op of a bare
/// window, or the first op of one whose lead is bare. Never without stamps.
#[inline(always)]
fn window_bare(lo: u32, b: u32) -> bool {
    if !STAMPS {
        return false;
    }
    let flags = TRACE_BARE.get();
    flags & dm::TRACE_WINDOW_BARE != 0 || flags & dm::TRACE_WINDOW_LEAD_BARE != 0 && b == lo
}
