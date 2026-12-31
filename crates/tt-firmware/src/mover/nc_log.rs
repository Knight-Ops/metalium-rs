//! RISCV NC's entry log (`dm::nc_log`) and the performance counters sampled into it
//! (`dm::nc_counters`), in a profile image.

use super::op_kinds::{op_kind, KIND_USE};
use super::stamps::{
    entry_begun, entry_detail, in_window, stamps_entry, trace_word, STAMPS, UNSTAMPED,
};
use super::totals::nc_clock;
use super::writes::{settle_multicasts, MCAST_RUN};
use super::{rd, wall_clock, wr, IS_NC, TXN};
use crate::M;
use tt_firmware::{noc, publish, LocalCell};
use tt_isa::dm::trace_mode::{TraceFlags, TraceWord};
use tt_isa::dm::{self, op, MoverError};

/// Whether RISCV NC logs the list it is about to run ([`dm::nc_log`]): B armed the log for the pair
/// ([`arm_nc_log`]). Never on B, nor in an image that cannot stamp.
#[inline(always)]
fn nc_log_armed() -> bool {
    STAMPS && IS_NC && trace_word().contains(TraceFlags::NC_LOG)
}

/// On B, before handing NC a pair's writer section: arm NC's entry log for it if the host asked
/// ([`TraceFlags::NC_LOG`]) and the pair falls inside the window (with no mode, B keeps no
/// window: every pair), or disarm it. Cold: a store a pair, in an image that can stamp.
#[cold]
#[inline(never)]
pub(super) fn arm_nc_log() {
    let word = trace_word();
    let on = word.contains(TraceFlags::NC_LOG) && (word.mode() == 0 || in_window());
    wr(
        dm::Mover::NC.at(dm::TRACE),
        if on { TraceFlags::NC_LOG.bits() } else { 0 },
    );
}

/// NC's entry log's state, in local data RAM: the words used and the records lost (each also in
/// the log's header), and the tag and clock of the last record.
#[link_section = ".local"]
static NC_LOG: LocalCell<[u32; 4]> = LocalCell::new([0; 4]);

/// Begin a logged list on NC: the header's counts read through a fence (the host zeroes them when
/// it reads the log, past this core's L0 cache), and an anchor.
#[inline(always)]
pub(super) fn nc_log_begin() {
    nc_log_load();
    nc_log(dm::nc_log::tag(dm::nc_log::ANCHOR, 0));
}

/// Take up the log's header, past this core's L0 cache.
#[inline(never)]
fn nc_log_load() {
    publish();
    NC_LOG.set([rd(dm::nc::LOG), rd(dm::nc::LOG + 4), u32::MAX, 0]);
}

/// Where the log's next `words` words go, counted as used, or 0 if they do not fit, a record counted
/// as lost.
#[inline(never)]
fn nc_log_take(words: u32) -> u32 {
    use dm::nc_log as l;
    let [used, lost, tag, clock] = NC_LOG.get();
    if l::HEADER_WORDS + used + words > dm::nc::LOG_WORDS {
        // The next record is not of this one's run.
        NC_LOG.set([used, lost + 1, u32::MAX, clock]);
        wr(dm::nc::LOG + 4, lost + 1);
        return 0;
    }
    NC_LOG.set([used + words, lost, tag, clock]);
    wr(dm::nc::LOG, used + words);
    dm::nc::LOG as u32 + 4 * (l::HEADER_WORDS + used)
}

/// Write a record of `tag` at `at` (`dm::nc_log::record`) and the counter's low word `now` after it:
/// an `ANCHOR`, or a sample's first two words.
#[inline(always)]
fn nc_log_clock(at: u32, tag: u32, now: u32) {
    wr(u64::from(at), dm::nc_log::record(tag, now));
    wr(u64::from(at + 4), now);
}

/// Before NC runs an entry (its words 0 to 3 and 6) of a list traced or logged (`word`,
/// [`trace_word`]): its begin stamped, with [`super::stamps::entry_stamp`]'s answer returned, then, in the log, the
/// multicast run it ends ([`nc_log_settled`]) and the entry itself (`dm::nc_log::tag_for`). One
/// call, so a list that is neither pays one test an entry.
#[cold]
#[inline(never)]
pub(super) fn nc_entry_noted(
    word: TraceWord,
    op: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    w6: u32,
) -> Result<u32, MoverError> {
    use dm::nc_log as l;
    let detail = entry_detail(op, w1, w2, w3);
    let mut stamped = UNSTAMPED;
    if word.mode() != 0 && stamps_entry(word, op) {
        stamped = entry_begun(detail);
    }
    if word.contains(TraceFlags::NC_LOG) {
        // `dm::nc_log::tag_for`: a credit's or a wait's argument is its detail's.
        let mut arg = dm::entry_arg(detail);
        let run = w6 == dm::MCAST_RUN_ACKS;
        if op == op::WRITE_L1_MCAST {
            arg = u32::from(!run);
        }
        if !(op == op::WRITE_L1_MCAST && run) {
            nc_log_settled()?;
        }
        nc_log(l::tag(u32::from(op_kind(op) & KIND_USE), arg));
    }
    Ok(stamped)
}

/// [`settle_multicasts`], logged if NC has a run's acknowledgements to count.
#[inline(never)]
fn nc_log_settled() -> Result<(), MoverError> {
    if MCAST_RUN.get().acks != 0 {
        nc_log(dm::nc_log::tag(dm::nc_log::SETTLE, 0));
    }
    settle_multicasts()
}

/// End a logged list on NC: once its last multicast run is settled and its writes have landed.
#[cold]
#[inline(never)]
pub(super) fn nc_log_end() -> Result<(), MoverError> {
    nc_log_settled()?;
    noc::wait(TXN);
    nc_log(dm::nc_log::tag(dm::nc_log::END, 0));
    Ok(())
}

/// Log `tag` at the counter's present value ([`dm::nc_log`]): an `ANCHOR` with argument 0 is a
/// list's begin, followed by the counter's low word; a record too long after the last is preceded
/// by a fresh anchor; a record of the tag before it that coalesces is left out; one that does not
/// fit is counted as lost.
#[cold]
#[inline(never)]
fn nc_log(tag: u32) {
    use dm::nc_log as l;
    let now = wall_clock();
    let [_, _, last_tag, last] = NC_LOG.get();
    let begin = tag == l::tag(l::ANCHOR, 0);
    let late = !begin && now.wrapping_sub(last) >= l::REANCHOR_CYCLES;
    if !begin && !late && tag == last_tag && l::coalesces(tag) {
        return;
    }
    let mut at = nc_log_take(1 + u32::from(begin) + 2 * u32::from(late));
    if at == 0 {
        return;
    }
    if begin || late {
        nc_log_clock(at, l::tag(l::ANCHOR, u32::from(late)), now);
        at += 8;
    }
    if !begin {
        wr(u64::from(at), l::record(tag, now));
    }
    let [used, lost, ..] = NC_LOG.get();
    NC_LOG.set([used, lost, tag, now]);
}

/// The counter table NC took up ([`dm::nc_counters`]).
pub(super) struct Counters {
    generation: LocalCell<u32>,
    /// The reads' count: 0 under a refused table or none.
    count: LocalCell<u32>,
    reads: [LocalCell<u32>; dm::nc_counters::MAX_READS as usize],
    /// Whether the pair being run was sampled as it was taken.
    sampled: LocalCell<bool>,
}

/// In local data RAM, emptied before the first list ([`super::prefetch::empty_pump`]).
#[link_section = ".local"]
pub(super) static COUNTERS: Counters = Counters {
    generation: LocalCell::new(0),
    count: LocalCell::new(0),
    reads: [const { LocalCell::new(0) }; dm::nc_counters::MAX_READS as usize],
    sampled: LocalCell::new(false),
};

impl Counters {
    /// No table taken up.
    #[inline(always)]
    pub(super) fn clear(&self) {
        self.generation.set(0);
        self.count.set(0);
        for read in &self.reads {
            read.set(0);
        }
        self.sampled.set(false);
    }
}

/// NC, as it takes a pair: the clock [`nc_clock`] gives, and first, in a profile image whose entry
/// log B armed for the pair, a `BEGIN` sample ([`dm::nc_counters`]). One line where `nc_clock()`
/// was, so no code of B's or of an ordinary image moves.
#[inline(always)]
pub(super) fn nc_take_pair() -> u32 {
    if STAMPS && IS_NC {
        nc_begin_sample();
    }
    nc_clock()
}

/// [`nc_take_pair`]'s sample, out of line: one call at each of its two places.
#[cold]
#[inline(never)]
fn nc_begin_sample() {
    let n = if nc_log_armed() {
        nc_counters_ready()
    } else {
        0
    };
    COUNTERS.sampled.set(n != 0);
    if n != 0 {
        nc_sample(dm::nc_counters::BEGIN, n);
    }
}

/// Is NC's section a list of entries ([`op::SHARED`])? If so, it is a pair taken, as a [`op::CALL`]
/// is ([`nc_take_pair`]): both arm NC's log through B's `begin_pair`, so both are sampled.
#[inline(always)]
pub(super) fn nc_shared_taken() -> bool {
    let shared = rd(M.at(dm::OP)) == op::SHARED && M == dm::Mover::NC;
    if shared {
        nc_take_pair();
    }
    shared
}

/// Before DONE is published: [`publish`], and first, if the pair was sampled as it was taken, an
/// `END` sample, once its writes have landed (the caller's `settle_end` waited for them).
#[inline(always)]
pub(super) fn nc_pair_done() {
    if STAMPS && IS_NC {
        nc_end_sample();
    }
    publish();
}

/// [`nc_pair_done`]'s sample, out of line, if the pair was sampled as it was taken.
#[cold]
#[inline(never)]
fn nc_end_sample() {
    if COUNTERS.sampled.get() {
        COUNTERS.sampled.set(false);
        nc_sample(dm::nc_counters::END_KIND, COUNTERS.count.get());
    }
}

/// The reads' count of the table at [`dm::nc_counters::TABLE`], taking up a new generation first:
/// every access checked before any is made, then the writes in order, each checked again as it is
/// made (the host may not change a table it has published, but its words are read twice). The
/// answers are [`dm::nc_counters::check`]'s, made on the words as they are read, so no copy of the
/// table is kept but its reads. 0 if there is none, or it was refused.
#[cold]
#[inline(never)]
fn nc_counters_ready() -> u32 {
    use dm::nc_counters as c;
    publish();
    let generation = rd(c::GENERATION);
    if generation == 0 {
        return 0;
    }
    if generation == COUNTERS.generation.get() {
        return COUNTERS.count.get();
    }
    let counts = rd(c::COUNTS);
    let (n, m) = (counts & 0xff, counts >> 8);
    let refused = if n == 0 || n > c::MAX_READS || m > c::MAX_WRITES {
        c::BAD_COUNTS
    } else {
        nc_counters_take(n, m)
    };
    let n = if refused == 0 { n } else { 0 };
    COUNTERS.generation.set(generation);
    COUNTERS.count.set(n);
    COUNTERS.sampled.set(false);
    wr(c::REFUSED, refused);
    wr(c::LOADED, generation);
    n
}

/// Check a table's `n` reads, kept in [`COUNTERS`], and `m` writes, and only then make the writes: 0, or
/// 1 + the index of the first access refused, the writes' after the reads'.
#[inline(always)]
fn nc_counters_take(n: u32, m: u32) -> u32 {
    use dm::nc_counters as c;
    for (i, slot) in (0..n).zip(&COUNTERS.reads) {
        let a = nc_address(c::READS as u32 + 4 * i, false);
        slot.set(a);
        if a == 0 {
            return 1 + i;
        }
    }
    for made in [false, true] {
        for j in 0..m {
            let at = c::WRITES as u32 + 8 * j;
            let a = nc_address(at, true);
            if a == 0 {
                return 1 + n + j;
            }
            if made {
                wr(u64::from(a), rd(u64::from(at + 4)));
            }
        }
    }
    0
}

/// The address the table's word at `at` names, or 0 (which no table may name) if it is not one its
/// writes (`write`) or its reads may ([`dm::nc_counters::allowed`]).
#[inline(never)]
fn nc_address(at: u32, write: bool) -> u32 {
    let a = rd(u64::from(at));
    if dm::nc_counters::allowed(a, write) {
        a
    } else {
        0
    }
}

/// Log a sample of kind `kind`: the clock, then the table's `n` reads ([`dm::nc_counters`]), or
/// count it lost if the log is full.
#[cold]
#[inline(never)]
fn nc_sample(kind: u32, n: u32) {
    use dm::nc_log as l;
    let now = wall_clock();
    nc_log_load();
    let at = nc_log_take(2 + n);
    if at == 0 {
        return;
    }
    nc_log_clock(at, l::tag(kind, n), now);
    let mut at = at + 8;
    for read in COUNTERS.reads.iter().take(n as usize) {
        wr(u64::from(at), rd(u64::from(read.get())));
        at += 4;
    }
}
