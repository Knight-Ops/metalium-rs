//! The data mover on RISCV B: GDDR <-> Tensix L1, driven by descriptors.
//!
//! Phase 9 keeps tensors in DRAM, and a Tensix kernel can only read L1 (the
//! unpackers take their operands from L1, `UNPACR_Regular.md:1`), so something
//! on the tile has to pull tiles in and push results out. That is RISCV B's job
//! here, as it is tt-metal's: the three T cores drive the coprocessor, and B is
//! free. B's image is resident -- loaded once and left running -- and the host
//! (later, the compute roles) hands it one descriptor at a time.
//!
//! The protocol, host side:
//! 1. wait until [`DONE`] equals the last sequence number submitted;
//! 2. write the descriptor words;
//! 3. write the next sequence number to [`SEQ`].
//!
//! The mover sees `SEQ` change, performs the copy in [`crate::noc::niu`] requests
//! of at most 16 KiB, waits for them all to complete, and writes `SEQ` to
//! [`DONE`]. On a refused descriptor it writes the reason to [`ERROR`] and
//! `SEQ` to `DONE` without moving anything, so the host never waits forever.

use crate::dram::{Dram, DramRange};

pub mod record;

/// The mover's mailbox: the page after the three role mailboxes
/// ([`crate::mailbox::role`]).
pub const MAILBOX_BASE: u64 = crate::mailbox::role::BASE + 3 * crate::mailbox::role::STRIDE;
// Its extent, mailbox and endpoints, is checked with every fixed block (`crate::l1::FIXED`).
const _: () = assert!(MAILBOX_BASE % 16 == 0);

/// Where the image is linked and loaded: RISCV B has no reset-PC override and
/// always starts at L1 offset 0 (`tensix::Core::B`).
pub const IMAGE_BASE: u64 = crate::tensix::Core::B.default_reset_pc() as u64;
/// The image may not reach the first role image ([`crate::l1::roles`]): the
/// three role images are packed against NC's slot with reset-PC overrides, so
/// B's slot is everything below them rather than only what lies under T0's
/// default reset PC.
pub const IMAGE_MAX: u64 = crate::l1::roles::BASE[0] - IMAGE_BASE;

// The runtime's own words (status, heartbeat, panic code) sit at the start of
// the mailbox, as in every image (`crate::mailbox::offset`); the descriptor
// follows them.

/// Host -> mover: the sequence number of the descriptor to run. Never 0.
pub const SEQ: u64 = MAILBOX_BASE + 0x20;
/// Mover -> host: the last sequence number finished (or refused).
pub const DONE: u64 = MAILBOX_BASE + 0x24;
/// Mover -> host: why the last descriptor was refused, or [`error::NONE`].
pub const ERROR: u64 = MAILBOX_BASE + 0x28;
/// [`op::READ`] or [`op::WRITE`].
pub const OP: u64 = MAILBOX_BASE + 0x2C;
/// DRAM channel index.
pub const CHANNEL: u64 = MAILBOX_BASE + 0x30;
/// Which of the channel's three endpoints to use.
pub const PORT: u64 = MAILBOX_BASE + 0x34;
/// Byte offset within the channel.
pub const DRAM_OFFSET: u64 = MAILBOX_BASE + 0x38;
/// Byte address in this tile's L1.
pub const L1_ADDR: u64 = MAILBOX_BASE + 0x3C;
/// Bytes to move.
pub const LEN: u64 = MAILBOX_BASE + 0x40;
/// This tile's own NoC #0 coordinate, as the host addresses it (translated on
/// silicon): the return address of every read. Written once, before start.
pub const MY_X: u64 = MAILBOX_BASE + 0x44;
pub const MY_Y: u64 = MAILBOX_BASE + 0x48;
/// The chip's usable-channel mask, as the host read it from the ARC
/// ([`Dram::usable_mask`]). Written once, before start: the mover can only
/// name channels the chip said it has.
pub const USABLE: u64 = MAILBOX_BASE + 0x4C;
/// Host -> mover: non-zero, record each list's entries and records through
/// the tile's timestamper (`crate::mailbox::trace`), which the host has
/// configured. Read at the start of every list, so the host may turn it on or
/// off between lists. Zero on the simulator, which does not model the event
/// stream (divergence row 54).
pub const TRACE: u64 = MAILBOX_BASE + 0x50;

/// [`TRACE`]'s non-zero values.
pub mod trace_mode {
    /// Every list, entry and record, as the host has always asked for: two timestamper stores around each
    /// entry, which also keep a run of reads out of the tight loop (the cost of tracing: ~94 cycles an
    /// encoded read, `docs/learnings/performance-log.md`, "What bounds one tile's read rate").
    pub const FULL: u32 = 1;
    /// The list's own begin and end and every entry but a plain or encoded read (a barrier's release, a
    /// kernel, a wait): what a benchmark that times lists needs, with the reads running as they do untraced.
    pub const LISTS: u32 = 2;
    /// The outermost list's begin and end and only the entries that bound an op's phases: its control
    /// (`LAUNCH`, `KERNEL`, `CB`, `POKE`), its kernels' wait (`KERNEL_WAIT`) and its barrier (`BARRIER`).
    /// Data entries are not stamped (the span less the rest is their time), so an op costs ~8 events, not
    /// ~25, and reads keep their untraced fast path: the profile mode's default
    /// (`tt_kernels::profile`).
    pub const OPS: u32 = 3;

    /// What B stamps, in `OPS` mode, as an entry headed by this op around each of a
    /// trace's fetches from GDDR: a chunk of its stream, or of a `PAIR_CALL`'s reader section (the
    /// read and the wait for it). No entry is headed by `CALL` (a stream's `CALL` is refused), so
    /// the stamp is never a real entry's.
    pub const FETCH: u32 = super::op::CALL;
    /// What B stamps, in `OPS` mode, as an entry headed by this op around its wait for
    /// NC to finish a pair's writer section (its fetch and its writes). A `PAIR_CALL` entry itself
    /// is never stamped, so the stamp is never a real entry's.
    pub const WRITER_WAIT: u32 = super::op::PAIR_CALL;
    /// What B stamps, in `OPS` mode, as an entry headed by this op around a prefetch `WAIT`
    /// ([`super::WAIT_PREFETCH`]): issuing the queued prefetch's last reads and waiting for them to
    /// land. `OPS` stamps no `WAIT` as itself, so there the stamp is the prefetch's; `FULL` stamps
    /// every `WAIT`, and the host counts those as data.
    pub const PREFETCH_WAIT: u32 = super::op::WAIT;
    /// What B stamps, in `OPS` mode, as an entry headed by `PAIR_CALL` with argument 1
    /// ([`super::entry_arg`]) around a pair's start: its checks of NC's state, the pair's
    /// dataflow initialized, and the writer section posted to NC. [`WRITER_WAIT`] is the same op
    /// with argument 0; no `PAIR_CALL` entry is stamped as itself.
    pub const PAIR_START: u32 = super::op::PAIR_CALL | 1 << 8;
    /// What B stamped, in `OPS` mode, as an entry headed by `CALL` with argument 1 around a trace
    /// chunk's patch pass (a replay's generation and barrier bases written into the chunk).
    /// No firmware stamps it since 2026-12-18: the mover adds the bases to each entry as it runs
    /// it, and the pass is gone. Kept so the profile mode still reads older dumps.
    pub const PATCH: u32 = super::op::CALL | 1 << 8;
    /// What B stamps, in `OPS` mode, as an entry headed by `CALL` with argument 2 around issuing
    /// the next pair's first reader chunk ahead of it (the mover's `fetch_ahead`): once an outer
    /// chunk has landed, and after a pair's reader section, before its wait for its writer.
    pub const READ_AHEAD: u32 = super::op::CALL | 2 << 8;

    /// The bits of [`super::TRACE`] that hold the mode (`FULL`, `LISTS`, `OPS`); the bits above
    /// are flags, read by B alone.
    pub const MODE: u32 = 0xff;
    /// Flag, with `OPS`: B also stamps its `WAIT_CREDIT` and `CREDIT` entries
    /// ([`ops_stamped_with`]), each with the credit word it names
    /// ([`super::entry_detail`]): the profile mode's pipeline detail, which times a reader's
    /// wait for a multicast strip and its frees.
    pub const CREDITS: u32 = 1 << 8;
    /// Flag: B arms RISCV NC's entry log ([`super::nc_log`]) for each pair whose reader section it
    /// runs inside the window, and disarms it for the others, through NC's own [`super::TRACE`]
    /// word (`Mover::NC.at(TRACE)`), whose mode bits stay zero: NC never stamps.
    pub const NC_LOG: u32 = 1 << 9;
    /// Flag, with `OPS`: B also stamps each stamped barrier's phases
    /// (`crate::mailbox::trace::RELEASE`): its arrival issued and landed, and the release, from
    /// unit 0's sight of the count through its multicast to each unit's sight of the release.
    /// The profile mode's release detail (`tt_kernels::profile_mode::Detail::Release`).
    pub const RELEASE: u32 = 1 << 10;
    /// Flag: B keeps its totals ([`super::b_totals`]), one row a barrier inside the window. Not with
    /// [`NC_LOG`] or the batch tables, whose log the rows lie in.
    pub const TOTALS: u32 = 1 << 11;
    /// Flag, with [`TOTALS`]: B also times every list entry by what it is
    /// ([`super::b_totals::of_entry`]), not only its records. Two clock reads and a sum an entry,
    /// ~94 cycles on card 0 (`step403_mover_totals`), so ops bound by their entries run slower:
    /// asked for alone (`TT_PROFILE_ENTRIES=1`), never by a plain profile.
    pub const ENTRIES: u32 = 1 << 12;

    /// Is an entry headed by `op` stamped in `OPS` mode?
    pub const fn ops_stamped(op: u32) -> bool {
        matches!(
            op,
            super::op::BARRIER
                | super::op::KERNEL_WAIT
                | super::op::LAUNCH
                | super::op::KERNEL
                | super::op::CB
                | super::op::POKE
                | super::record::POKE_RUN
        )
    }

    /// Is an entry headed by `op` stamped in `OPS` mode, with the [`CREDITS`] flag if `credits`?
    pub const fn ops_stamped_with(op: u32, credits: bool) -> bool {
        ops_stamped(op) || (credits && matches!(op, super::op::WAIT_CREDIT | super::op::CREDIT))
    }
}

/// The detail an entry's `ENTRY_BEGIN` and `ENTRY_END` stamps carry
/// (`crate::mailbox::trace::ENTRY_BEGIN`): its op in bits 0..8, and in bits 8..12 what the host
/// needs to tell entries of one op apart ([`entry_arg`]): a `CB`'s stream and action
/// (`stream << 2 | action`), a `WAIT_CREDIT`'s or `CREDIT`'s credit word ([`credit_index`]). 0
/// for every other op.
pub const fn entry_detail(w: &[u32; 8]) -> u32 {
    // The address first, so a mover looks one up in one place.
    let credit = match w[0] {
        op::WAIT_CREDIT => w[1],
        op::CREDIT => w[3],
        _ => 0,
    };
    let arg = match w[0] {
        op::CB => (w[1] & 3) << 2 | (w[2] & 3),
        op::WAIT_CREDIT | op::CREDIT => credit_index(credit),
        _ => 0,
    };
    (w[0] & ENTRY_OP) | arg << 8
}

/// The op bits of an [`entry_detail`].
pub const ENTRY_OP: u32 = 0xff;

/// The op of an [`entry_detail`].
pub const fn entry_op(detail: u32) -> u32 {
    detail & ENTRY_OP
}

/// The argument of an [`entry_detail`].
pub const fn entry_arg(detail: u32) -> u32 {
    (detail >> 8) & 0xf
}

/// Which of [`CREDITS`]'s words `addr` is, or 15 for a word elsewhere (in `crate::l1::LISTED`).
pub const fn credit_index(addr: u32) -> u32 {
    if addr as u64 >= CREDITS && (addr as u64) < CREDITS_END {
        ((addr as u64 - CREDITS) / 16) as u32
    } else {
        15
    }
}
const _: () = assert!(CREDIT_WORDS < 15);
/// Mover -> host: how many of the mover's NoC requests had to wait for room
/// under the in-flight cap (`crate::noc::niu::InFlight`), since the host last
/// zeroed it. Written only when one did, so the normal path never touches it.
pub const THROTTLE_STALLS: u64 = MAILBOX_BASE + 0x54;
/// Mover -> host: the tile-counter cycles those requests waited, in total
/// (wrapping).
pub const THROTTLE_CYCLES: u64 = MAILBOX_BASE + 0x58;
/// Host -> mover: the in-flight cap to use, 0 for
/// `crate::noc::niu::MAX_IN_FLIGHT`. Read at the start of every list. Lower
/// caps are for the gates that force the throttle.
pub const IN_FLIGHT_CAP: u64 = MAILBOX_BASE + 0x5C;
/// The in-flight cap a tile's mover starts with (`tt_kernels::dm::DataMover::
/// start`), against `MAX_IN_FLIGHT` (128) for 0: with every tile reading, eight
/// requests in flight each spread the NoC's service evenly between tiles, and
/// the card's reads rise from 425 to 467 GB/s at 64 KiB entries and to 496 at
/// 16 KiB, against 3-4% off one tile's small reads
/// (`docs/learnings/performance-log.md`, "What holds card reads").
pub const TILE_IN_FLIGHT_CAP: u32 = 8;
/// The NoC transaction ID RISCV B's requests carry (`PACKET_TAG` bits 10..14),
/// and NC's: the mover's `TXN`.
pub const TXN_B: u8 = 2;
pub const TXN_NC: u8 = 4;
/// The NoC transaction ID of RISCV B's prefetch reads ([`record::GATHER_PREFETCH`]): apart from
/// [`TXN_B`], so the entries that drain B's moves -- a kernel's launch, a barrier, a chunk's end
/// -- leave them in flight. Only an [`op::WAIT`] with [`WAIT_PREFETCH`] drains them, which the
/// op that reads what they bring puts before its kernel (`docs/guide/matmul.md`).
/// Its cap is [`TILE_IN_FLIGHT_CAP`], set once when the mover starts.
pub const TXN_PREFETCH: u8 = 6;
/// The NoC transaction ID of RISCV NC's multicasts ([`op::WRITE_L1_MCAST`]): apart from
/// [`TXN_NC`], whose counter a broadcast would leave meaningless. Nothing waits on it: a multicast
/// is counted by its acknowledgements.
pub const TXN_NC_MCAST: u8 = 7;
/// The NoC transaction ID of RISCV B's trace fetches read ahead: the next [`op::PAIR_CALL`]'s first
/// reader chunk, into [`crate::dataflow::AHEAD_CHUNK`] while B runs the entries before the pair.
/// Apart from [`TXN_B`], whose drain at every chunk's end would wait for it. Only B waits on it,
/// before it runs that chunk and at a list's end: an ID's outstanding count is the tile's NIU's,
/// so NC waiting on it would wait for B's reads (`docs/learnings/silicon-operating-notes.md`,
/// "A transaction ID's outstanding count is the tile's"). Its cap is [`TILE_IN_FLIGHT_CAP`], set
/// once when the mover starts.
pub const TXN_FETCH: u8 = 8;
/// The NoC transaction IDs of a mover's credits ([`op::CREDIT`]): B's and NC's, apart from every
/// other ID and from each other, since an ID's outstanding count is the tile's NIU's and each mover
/// waits for its own credit's response.
pub const TXN_CREDIT_B: u8 = 9;
pub const TXN_CREDIT_NC: u8 = 10;
/// Word 6 of an [`op::WRITE_L1_MCAST`]: its acknowledgements are waited for by the entry after it.
pub const MCAST_RUN_ACKS: u32 = 1;
/// The most bytes one [`op::WRITE_L1_MCAST`] moves: NC issues it as requests of at most
/// `crate::noc::niu::MAX_REQUEST_BYTES` (a multicast product's strip, up to 16 of them).
pub const MCAST_LEN_MAX: u32 = 16 * crate::noc::niu::MAX_REQUEST_BYTES;

/// [`op::WRITE_L1_MCAST`]'s word 1 for the rectangle `start..=end`.
pub const fn mcast_corners(start: (u8, u8), end: (u8, u8)) -> u32 {
    u32::from_le_bytes([start.0, start.1, end.0, end.1])
}
/// [`op::WAIT`]'s word 1 for a wait that also drains the prefetch reads ([`TXN_PREFETCH`]).
pub const WAIT_PREFETCH: u32 = 1;
const _: () = assert!(IN_FLIGHT_CAP + 4 <= BARRIER_COUNTER);
/// The barrier counter [`op::BARRIER`] increments, in the coordinating tile's
/// mover mailbox; zeroed by the host before the session's first barrier.
pub const BARRIER_COUNTER: u64 = MAILBOX_BASE + 0x60;
/// Where a mover's barrier polls land in its own L1: the same offset modulo
/// 16 as the counter, as a NoC read between L1s requires.
pub const BARRIER_POLL: u64 = MAILBOX_BASE + 0x70;
/// Where the atomic increment's old value lands.
pub const BARRIER_RET: u64 = MAILBOX_BASE + 0x80;
/// Where a credit's atomic increment ([`op::CREDIT`]) returns the word's old value, in the issuing
/// mover's mailbox ([`Mover::at`]). Nothing reads it.
pub const CREDIT_RET: u64 = MAILBOX_BASE + 0x84;

/// Host -> RISCV B, `dm_b_probe`'s only (a `profile` image; compiled out of every other): what a gather's tile
/// reads skip, as [`probe_gather::MAGIC`] with [`probe_gather::SKIP_CHECKS`] and / or
/// [`probe_gather::SKIP_ISSUE`]; anything else is ignored. Read at each record's start. A timing
/// probe of a gather's per-tile cost (`silicon_bench_memory::mover_gather_rate`): with the
/// issue skipped nothing is read, so a product run under it is wrong.
pub const PROBE_GATHER: u64 = MAILBOX_BASE + 0x88;
const _: () = assert!(CREDIT_RET + 4 <= PROBE_GATHER && PROBE_GATHER + 4 <= MAILBOX_BASE + 0x90);

/// [`PROBE_GATHER`]'s word.
pub mod probe_gather {
    /// The word's high half when it means anything: a stale word does not.
    pub const MAGIC: u32 = 0x9A7E_0000;
    /// Build each tile's request without [`super::ReadPlan::read`]'s checks.
    pub const SKIP_CHECKS: u32 = 1;
    /// Make each tile's request but do not issue it.
    pub const SKIP_ISSUE: u32 = 2;
    /// Make no request at all: the record's expansion and the sink's call alone.
    pub const SKIP_REQUEST: u32 = 4;
    /// The probe's modes, if `word` names them.
    pub const fn modes(word: u32) -> u32 {
        if word & 0xFFFF_0000 == MAGIC {
            word & (SKIP_CHECKS | SKIP_ISSUE | SKIP_REQUEST)
        } else {
            0
        }
    }
}
const _: () = assert!(CREDIT_RET + 4 <= QUEUE_HEAD);
/// The word of a wait-only `op::BARRIER` that says how many barriers it stands for: the
/// profile mode's window counts it as that many arrivals.
pub const BARRIER_STANDS_FOR: usize = 5;
const _: () = assert!(BARRIER_COUNTER % 16 == BARRIER_POLL % 16);
/// The word of an `op::BARRIER` that asks for the coordinator's release (1) rather than polling
/// its counter (0).
pub const BARRIER_RELEASE_MODE: usize = 6;
/// The last barrier target the coordinator released to this tile (`op::BARRIER` word 6): written
/// by the coordinator's NoC multicast, read by this tile's B in its own L1. Zeroed by the host
/// with the counter.
pub const BARRIER_RELEASE: u64 = MAILBOX_BASE + 0x100;
/// The coordinator's copy of the target it multicasts, the same offset modulo 16 as
/// [`BARRIER_RELEASE`], as a NoC write between L1s requires.
pub const BARRIER_RELEASE_STAGE: u64 = MAILBOX_BASE + 0x110;
const _: () = assert!(BARRIER_RELEASE % 16 == BARRIER_RELEASE_STAGE % 16);
/// Host -> the coordinator: the rectangles its release reaches, `[count, (hi, acks) x count]`,
/// `hi` a rectangle's `NOC_RET_ADDR_HI` on NoC #0 (`noc::multicast::Rect::hi`) and `acks` its
/// tile count. Every tile of every rectangle is a surviving Tensix tile (`Rect::new`), and none
/// is the coordinator's.
pub const BARRIER_RECTS: u64 = MAILBOX_BASE + 0x120;
/// Most rectangles at [`BARRIER_RECTS`]: `noc::multicast::full_grid_except`'s.
pub const BARRIER_RECTS_MAX: u32 = 8;
const _: () = assert!(BARRIER_RECTS + 4 + BARRIER_RECTS_MAX as u64 * 8 <= RESERVED_ENDPOINTS);
/// Reserved: 512 bytes of B's mailbox page that held the endpoint bitmap of the host-encoded reads'
/// card-side guard, retired on 2026-11-28 with the fast read mode (`fast-reads`,
/// `docs/learnings/failed-approaches.md`). Left in place so that nothing after it moves; its first
/// word is [`SPLIT_EARLY`], the rest free for a new use.
pub const RESERVED_ENDPOINTS: u64 = MAILBOX_BASE + 0x200;
/// The end of [`RESERVED_ENDPOINTS`].
pub const RESERVED_ENDPOINTS_END: u64 = RESERVED_ENDPOINTS + 0x200;
/// The tile's op-level credit words ([`op::CREDIT`], [`op::WAIT_CREDIT`]): [`CREDIT_WORDS`] words,
/// each alone in its 16 bytes ([`credit_word`]), past B's mover mailbox and its reserved bytes, in
/// L1 no arena or capture plans into. An op's own L1 is overwritten by other ops' tiles between
/// two ops that hand data across tiles, so a count kept there would have to be zeroed as the op
/// starts, which races with a peer that credits early. These words stay put: the host zeroes them
/// when the tile's movers start, and an op that counts in one returns it to zero after its last
/// wait on it (a credit of minus its total), so the next op finds them at zero. The barrier
/// between the two orders that return before any peer's next credit
/// (`docs/learnings/dataflow-compiler.md` §7).
pub const CREDITS: u64 = MAILBOX_BASE + 0x400;
/// How many words [`CREDITS`] holds.
pub const CREDIT_WORDS: u32 = 8;
/// The end of [`CREDITS`].
pub const CREDITS_END: u64 = CREDITS + CREDIT_WORDS as u64 * 16;
/// RISCV B's batch log, in a `profile` image: T0's and T2's batch tables
/// (`crate::mailbox::BATCH_TIMES`) copied after each kernel that kept them, one record each,
/// for the host to read with the stamps (`crate::mailbox::trace::BATCH_BASE` names a record).
/// Word 0 is the words used after it, which the host zeroes when it reads the log; a record
/// is a header (its batches, with `trace::BATCH_TRUNCATED` and `trace::BATCH_MISMATCHED`), then
/// each batch's three T0 clock reads and three T2 reads, then each role's run totals
/// (`crate::mailbox::ROLE_TOTAL_WORDS` a role, T0, T1, T2).
pub const BATCH_LOG: u64 = CREDITS_END;
/// The end of [`BATCH_LOG`]: NC's mailbox.
pub const BATCH_LOG_END: u64 = nc::MAILBOX_BASE;
/// Words of [`BATCH_LOG`], its count word included.
pub const BATCH_LOG_WORDS: u32 = ((BATCH_LOG_END - BATCH_LOG) / 4) as u32;
const _: () = assert!(
    BATCH_LOG_WORDS
        >= 1 + 1 + 6 * crate::mailbox::BATCH_TIMES_MAX + 3 * crate::mailbox::ROLE_TOTAL_WORDS
);

/// Credit word `i` of [`CREDITS`], alone in its 16 bytes.
pub const fn credit_word(i: u32) -> u32 {
    assert!(i < CREDIT_WORDS);
    (CREDITS + i as u64 * 16) as u32
}
const _: () = assert!(RESERVED_ENDPOINTS_END <= CREDITS);
const _: () = assert!(CREDITS_END <= nc::MAILBOX_BASE);
/// Whether a credit's or a credit wait's word may be at `addr`: a word of
/// [`crate::l1::LISTED`] (a channel's, in its op's L1) or of [`CREDITS`].
pub const fn credit_addr(addr: u32) -> bool {
    addr % 4 == 0
        && (crate::l1::LISTED.contains(addr as u64, 4)
            || (addr as u64 >= CREDITS && addr as u64 + 4 <= CREDITS_END))
}

/// The mover's list queue (`isa-coverage.md` X4a): the host writes a
/// list into the ring of entries at [`LIST`] (never across its end), a slot
/// `(first entry, entries)` into [`QUEUE_SLOTS`], and then bumps
/// [`QUEUE_HEAD`]; the mover runs queued lists in order, bumping
/// [`QUEUE_DONE`] after each. So the host enqueues and goes on, and waits only
/// when it needs a result. A list that fails stops the queue:
/// [`QUEUE_ERROR`] says why and [`QUEUE_ERROR_AT`] which list, and nothing
/// more runs until the host restarts the mover.
pub const QUEUE_HEAD: u64 = MAILBOX_BASE + 0x90;
/// Lists run so far (wrapping).
pub const QUEUE_DONE: u64 = MAILBOX_BASE + 0x94;
/// The first failed list's `tt_isa::dm::error` code, or [`error::NONE`].
pub const QUEUE_ERROR: u64 = MAILBOX_BASE + 0x98;
/// The failed list's number: `QUEUE_DONE + 1` when it failed.
pub const QUEUE_ERROR_AT: u64 = MAILBOX_BASE + 0x9C;
/// The slots: list `n` is in slot `n % QUEUE_LEN`, as `first | entries << 16`.
pub const QUEUE_SLOTS: u64 = MAILBOX_BASE + 0xA0;
/// Slots in the queue.
pub const QUEUE_LEN: u32 = 16;
const _: () = assert!(QUEUE_SLOTS + QUEUE_LEN as u64 * 4 <= WRITE_NOC);

/// Host -> mover: which NIU the mover's GDDR writes go out on, [`write_noc`].
/// Read at the start of every list, by NC's image only: B writes on NoC #0. Reads always go out on NoC #0: on NoC #1
/// their data climbs the DRAM columns and shares one row's link, a single
/// link's bandwidth for the whole row (`silicon_bench_memory::
/// gddr_aggregate_nocs`, 4 tiles: 86 GB/s against 320). Barriers stay on
/// NoC #0. Each request's port is the entry's mapped onto the ports its NIU
/// owns (`crate::dram::DramChannel::port_for`), so no endpoint ever sees both
/// NoCs.
pub const WRITE_NOC: u64 = MAILBOX_BASE + 0xE0;
/// Completed trace chunks (wrapping), including nested retained streams.
/// Unlike queue completion, this advances during a long `CALL`. Only completed
/// work counts: a stalled read or kernel must not refresh the host watchdog.
pub const TRACE_PROGRESS: u64 = MAILBOX_BASE + 0xE4;
/// Mover -> host: what this image was built to do ([`caps`]), written once as the
/// mover starts. Zero until it has: the host waits for [`caps::VALID`]. The host
/// reads it instead of assuming which firmware it loaded.
pub const CAPS: u64 = MAILBOX_BASE + 0xEC;
const _: () = assert!(TRACE_PROGRESS + 4 <= CAPS);

/// Host -> RISCV B: 1 splits each barrier in two (on by default;
/// `docs/learnings/streaming-dataflow-architecture.md`): B arrives at an `op::BARRIER` at once and waits for it only
/// before the first later entry that is not its own control ([`split_early`]), so the next op's
/// start (a pair's start, its reader chunk's fetch and patch, the roles' descriptors and launch)
/// runs under the barrier's release. The coordinator checks its counter between those entries and
/// releases as soon as it can. Anything else is off. Read at the start of every list; NC and the
/// gather probe ignore it; a `profile` image stamps the deferred wait ([`SPLIT_WAIT`]). (Until
/// 2026-11-28 the word was the key of the host-encoded reads' checksum.)
pub const SPLIT_BARRIERS: u64 = MAILBOX_BASE + 0xF0;
const _: () = assert!(CAPS + 4 <= SPLIT_BARRIERS);

/// Mover -> host, RISCV B with [`SPLIT_BARRIERS`] on: how many entries it ran between arriving at
/// a barrier and waiting for it (wrapping; the host zeroes it as the mover starts). For gates.
pub const SPLIT_EARLY: u64 = RESERVED_ENDPOINTS;
/// What a mover waits for while its wait reason is [`crate::dataflow::ACK_WAIT`]: `[before,
/// expected]`, the NIU's `NIU_MST_WR_ACK_RECEIVED` when the multicasts began and how many
/// acknowledgements they are owed (NoC #1's on NC, NoC #0's on B). Written as such a wait starts, so
/// a mover that stalls or is cancelled in one names it; the counter itself the host reads from the
/// NIU. In [`RESERVED_ENDPOINTS`]' free words.
pub const ACK_WAIT: u64 = RESERVED_ENDPOINTS + 0x10;
const _: () = assert!(ACK_WAIT > SPLIT_EARLY && ACK_WAIT + 8 <= RESERVED_ENDPOINTS_END);

/// Whether an entry headed by `w` may run on RISCV B between its arrival at a barrier and its wait
/// for it ([`SPLIT_BARRIERS`]): it touches nothing another unit can see or still uses. A role
/// mailbox word (`POKE`, `POKE_RUN`), the roles' generation (`LAUNCH`: a kernel reads only what B
/// moved before the barrier or pushes after the wait, and writes L1 only once an input pushed after
/// the wait has reached it: every kernel has one), a pad (`WAIT` without the prefetch), and a
/// pair's start (`PAIR_CALL`: its dataflow words, its reader chunk fetched from the stream and
/// patched, NC told only once B has waited). Everything else waits first.
pub const fn split_early(w: &[u32; 8]) -> bool {
    matches!(
        w[0],
        op::LAUNCH | op::POKE | op::PAIR_CALL | record::POKE_RUN
    ) || (w[0] == op::WAIT && w[1] == 0)
}

/// Host -> mover: which ops of a list are stamped while [`TRACE`] is on, `lo | hi << 16`: only the entries
/// run while `lo <= barriers < hi`, `barriers` counting the `BARRIER` entries the outermost list has run
/// so far (each op of a multi-unit list ends in one, so it is the op's index). `hi == 0` stamps every
/// entry. A replay too long for the stamp buffer is profiled a window at a time over successive replays
/// (`tt_kernels::profile`). Read at the start of each outermost list.
pub const TRACE_WINDOW: u64 = MAILBOX_BASE + 0xF4;
const _: () = assert!(MAILBOX_BASE + 0xF0 + 4 <= TRACE_WINDOW);
/// Host -> RISCV B: [`TXN_PREFETCH`]'s in-flight cap, applied as each list starts (nothing is then
/// in flight on it: the last list's end drained it); 0 is [`TILE_IN_FLIGHT_CAP`]. Prefetch reads
/// share GDDR with the ops they run under, whose latency-bound reads queue behind them
/// (`docs/guide/matmul.md`).
pub const PREFETCH_CAP: u64 = MAILBOX_BASE + 0xF8;
/// The [`PREFETCH_CAP`] a host sets unless told otherwise (`tt_kernels::dm::DataMover::start`,
/// `TT_PREFETCH_CAP`): two reads in flight, where busy-unit prefetch measured best on a 1.7B decode
/// step (18.40 ms against 18.73 at 4 and 19.08 at 8, `docs/learnings/performance-log.md`).
pub const PREFETCH_CAP_DEFAULT: u32 = 2;
/// Host -> RISCV B: the in-flight cap of a weight stream's reads (`record::GATHER_STREAM`),
/// read as each such record starts; 0 is [`TILE_IN_FLIGHT_CAP`]. The low 16 bits are an FP32
/// stream's, the high 16 a stream of packed weights' (`record::gather_b_packed`: BF16, half the
/// bytes a read, or BFP; 0 there is the low half's) ([`stream_caps`]). One cap serves every packed
/// format until a measurement asks for one by slot size (`docs/learnings/dataflow-compiler.md` §8).
pub const STREAM_CAP: u64 = MAILBOX_BASE + 0xFC;
/// [`STREAM_CAP`]'s word for an FP32 stream's cap and a BF16 stream's.
pub const fn stream_caps(f32_cap: u32, bf16_cap: u32) -> u32 {
    (f32_cap & 0xffff) | (bf16_cap & 0xffff) << 16
}
/// The cap [`STREAM_CAP`]'s `word` gives a stream record, BF16 (`bf16`) or not.
pub const fn stream_cap(word: u32, bf16: bool) -> u32 {
    let cap = if bf16 && word >> 16 != 0 {
        word >> 16
    } else {
        word & 0xffff
    };
    if cap == 0 {
        TILE_IN_FLIGHT_CAP
    } else {
        cap
    }
}
const _: () = assert!(PREFETCH_CAP + 4 <= STREAM_CAP);
const _: () = assert!(STREAM_CAP + 4 <= MAILBOX_BASE + 0x100);
/// The [`STREAM_CAP`] a host sets unless told otherwise (`tt_kernels::dm::DataMover::start`,
/// `TT_STREAM_CAP`): two reads in flight. With every B read at 2, a 1.7B decode step measured
/// 17.27 / 18.91 ms against 18.28 / 19.84 at the tile cap of 8 (4: 17.80 / 19.32, 1: 18.13 /
/// 19.99), its products' units served evenly (`docs/learnings/performance-log.md`).
pub const STREAM_CAP_DEFAULT: u32 = 2;
/// [`STREAM_CAP_DEFAULT`] for a stream of BF16 weights (`TT_STREAM_CAP_BF16`): three in flight, half
/// the bytes each. SmolLM2-1.7B with its weights stored BF16, 96 stream units (card 0, 2026-10-26):
/// 11.91 / 13.14 ms at 2, 11.77 / 12.99 at 3, 11.70 / 12.93 at 4 (32 / 256-token prompts), where an
/// FP32 stream at 3 is slower (16.82 -> 17.15 ms).
pub const STREAM_CAP_BF16_DEFAULT: u32 = 3;
const _: () = assert!(TRACE_WINDOW + 4 <= PREFETCH_CAP);
const _: () = assert!(PREFETCH_CAP + 4 <= MAILBOX_BASE + 0x100);

/// [`CAPS`]'s bits.
pub mod caps {
    /// The word has been written (every image sets it, so zero means "not yet").
    pub const VALID: u32 = 1 << 31;
    // Bits 0 and 1 are retired, never to be reused: the fast read mode (`fast-reads`, host-encoded
    // reads) and its card-side guard (`encoded-guard`), deleted on 2026-11-28.
    /// The image stamps its work through the tile's timestamper when [`super::TRACE`] asks (the
    /// `profile` feature). Without it the stamping code is not in the image at all, so a run that
    /// does not profile pays nothing for it, and the host refuses to profile.
    pub const STAMPS: u32 = 1 << 2;
}

/// [`WRITE_NOC`]'s values. Anything else is [`write_noc::NOC0`].
pub mod write_noc {
    /// Writes through NoC #0's NIU, with the reads: what the mover always did.
    pub const NOC0: u32 = 0;
    /// Writes through NoC #1's NIU, on GDDR port 1 of every channel. Both
    /// NIUs translate coordinates the same way (`NoC/Coordinates.md`,
    /// "Coordinate Translation"), so the entries are unchanged.
    pub const NOC1: u32 = 1;
    /// Write entries alternate between the two NIUs, NoC #0 first in each
    /// list, each through a port its NIU owns. The two NoCs' write paths into
    /// GDDR share no links -- NoC #0's run down the two DRAM columns, NoC
    /// #1's along port 1's rows into them -- so their bandwidths can add.
    pub const ALTERNATE: u32 = 2;
}

/// A queue slot's word: a list of `entries` from ring entry `first`.
pub const fn queue_slot(first: u32, entries: u32) -> u32 {
    first | (entries << 16)
}

pub mod op {
    /// Shared packet: `[PAIR, reader_entries, writer_entries, capacity,
    /// barrier_trailers, 0, 0, 0]`, then reader, writer and optional barrier.
    pub const PAIR: u32 = 0x40;
    /// Retained region: `[PAIR_CALL, read_ch, read_off, read_count,
    /// write_ch, write_off, write_count, capacity]`. Only B starts the pair.
    pub const PAIR_CALL: u32 = 0x41;
    /// Buffer action: `[CB, stream, action, capacity, 0, 0, 0, 0]`, `stream`
    /// 0 for the input credits, 1 for the output's, 2 for a transfer's
    /// ([`crate::dataflow::Stream`]).
    pub const CB: u32 = 0x42;
    /// NC descriptor: run immutable writer entries from B's list ring.
    pub const SHARED: u32 = 0x43;
    /// B waits on a counter: `[RELEASED, target_u16, which, 0, ...]`
    /// ([`crate::dataflow::Release`]). `which` 0 waits for `target` output
    /// batches written out and released by NC; 1 for `target` output batches
    /// packed by T2 (their pack retired, whatever NC is still writing); 2 for
    /// `target` transfer batches written out and released by NC.
    pub const RELEASED: u32 = 0x44;
    /// DRAM -> L1.
    pub const READ: u32 = 1;
    /// Copy aligned words inside the data arena: [COPY_WORDS, src, dst,
    /// count, src_stride, dst_stride, reps, rep_strides]. Strides are in bytes. B waits
    /// for preceding reads before copying; this performs no arithmetic.
    ///
    /// `reps` 0 copies once (then `rep_strides` is 0); 2 to [`COPY_REPS_MAX`] repeats the
    /// `count` copies that many times, the `r`th from `src + r * src_rep` to
    /// `dst + r * dst_rep`, `rep_strides` holding the two unsigned 16-bit byte steps
    /// ([`copy_rep_strides`]). 1 is refused: one form a copy.
    pub const COPY_WORDS: u32 = 0x45;
    /// Copy aligned 16-bit datums in the data arena, with byte strides.
    /// Same descriptor as COPY_WORDS. Used for bit-preserving BF16 views.
    pub const COPY_HALFWORDS: u32 = 0x46;
    /// The most repetitions one [`COPY_WORDS`] or [`COPY_HALFWORDS`] runs.
    pub const COPY_REPS_MAX: u32 = 1024;

    /// A copy's word 7: the source's and the destination's byte steps between repetitions.
    pub const fn copy_rep_strides(src_rep: u16, dst_rep: u16) -> u32 {
        src_rep as u32 | (dst_rep as u32) << 16
    }
    /// BF16 tile padding fill, same descriptor/region convention as FILL.
    pub const FILL_HALFWORDS: u32 = 0x47;
    /// Validate a packed tile of canonical device status flags before NC
    /// writes a result: `[CHECK_FLAGS, slot, rows, cols, 0, ...]`.
    /// Only valid logical lanes are checked; zero reports DOMAIN.
    pub const CHECK_FLAGS: u32 = 0x48;
    /// NC slides a dense row's chosen datums together, in L1, before it writes them:
    /// `[COMPACT, flags, keys, ids, count, first, keep, fill]` ([`crate::compact`]). Of the first
    /// `count` places those whose flag is 1 are kept, in order: their keys to the front of `keys`
    /// (0: no keys), their ids over `flags` from its front, an id being `ids`' datum at the place
    /// or, where `ids` is 0, `first` plus the place. The rest of the first `keep` places is `fill`
    /// among the ids and [`crate::compact::NONE`] among the keys. More kept than `keep` is DOMAIN.
    pub const COMPACT: u32 = 0x51;
    /// B selects one datum per row using resident I32 indices. All three slots
    /// are in L1: `[INDEX_PICK, indices, source, output, bound, first, rows,
    /// flags]`, `flags` built by [`index_pick_flags`]: the datum's bytes (2 or 4),
    /// the index columns `n` (column `c` of the indices picks into column `c` of
    /// the output; 0 is 1) and the source's tiles `t` (0 is 1), consecutive slots
    /// of the datum's tile holding columns `first..first + 32 t`. Indices outside
    /// `0..bound` report DOMAIN before any indexed access; an index outside the
    /// source's columns picks nothing.
    pub const INDEX_PICK: u32 = 0x49;
    /// Retired: `READ_ENCODED`, a GDDR read the host encoded and the card trusted on a checksum,
    /// deleted on 2026-11-28 with the fast read mode (`fast-reads`,
    /// `docs/learnings/failed-approaches.md`). Never reused: every image refuses it as an unknown
    /// op, which `step172_encoded_reads` holds.
    pub const RETIRED_READ_ENCODED: u32 = 0x4A;
    /// L1 -> DRAM.
    pub const WRITE: u32 = 2;
    /// L1 -> another Tensix tile's L1: `[WRITE_L1, x, y, to, from, len, 0, 0]`, [`WRITE`]'s
    /// shape with a tile for a channel and port. RISCV NC writes `len` bytes of its own tile's L1
    /// at `from` to `to` in the L1 of the tile at `(x, y)`, through the NIU its writes go out on
    /// ([`super::WRITE_NOC`]). `(x, y)` is the tile's coordinate as the session names it, which
    /// with translation on is the same on both NoCs (`step50_noc1`). Both ranges inside
    /// `crate::l1::LISTED`, congruent mod 16; `len` at most `crate::noc::niu::MAX_REQUEST_BYTES`;
    /// `(x, y)` a coordinate a Tensix tile could have (`crate::noc::grid::is_tensix_geometry`),
    /// which is all the card can check: the host narrows it to the tiles of its session that read
    /// what is written, and every one of them exists (`docs/guide/l1-residency.md`).
    /// **Or an Ethernet tile's translated coordinate** (`crate::noc::grid::is_ethernet_translated`),
    /// writing into its E1 ring's TX slots (`crate::eth::tensix_may_write`), which NC runs only on
    /// NoC #1 with its writes not alternating (else [`super::error::DIRECTION`]): E1 is on NoC #1,
    /// and base firmware on E0 uses NoC #0 (`docs/guide/multi-card.md`).
    /// Response-marked, so the drain at a list's end waits for it: a unit's writes have landed
    /// before it reports done and arrives at its barrier. NC's only. Only in a list entry.
    pub const WRITE_L1: u32 = 0x24;
    /// L1 -> the L1 of every tile of a rectangle: `[WRITE_L1_MCAST, corners, 0, to, from, len, 0,
    /// 0]`, [`WRITE_L1`] to each of the tiles `x0..=x1` by `y0..=y1`, `corners` `x0 | y0 << 8 |
    /// x1 << 16 | y1 << 24` ([`super::mcast_corners`]). One response-marked, path-reserved
    /// multicast (`crate::noc::multicast::registers_to`) through NoC #1, which NC's writes must go
    /// out on ([`super::WRITE_NOC`]; NoC #0 is [`super::error::DIRECTION`]): RISCV NC counts the
    /// rectangle's acknowledgements on that NIU's write-ack counter before it runs the next
    /// entry, having first waited for its earlier writes. A multicast's ID counter proves nothing
    /// (one up, one down a recipient), nothing else NC sends is then in flight to add to the
    /// count, and B, which shares the tile's NIUs, never writes through NoC #1 (NoC #0's counter
    /// is B's barrier release's). So its writes too have landed before NC reports done. Every tile of the
    /// rectangle must be one a Tensix tile could have (`crate::noc::grid::is_tensix_geometry`):
    /// no non-memory or DRAM column inside it, which a broadcast would otherwise rely on masks to
    /// skip; the tile running it may be one of several, and gets nothing (the NIU leaves the sender
    /// out, and one acknowledgement fewer comes back), never the only one; the ranges as
    /// [`WRITE_L1`]'s, or, with `len` 16, one op-level credit word ([`super::CREDITS`]) to another
    /// (a count set in other tiles' credit words: `tt_kernels::tile_op::multicast`'s ready
    /// words). The host narrows the rectangle to its session's tiles. NC's only. Only in a list
    /// entry.
    ///
    /// `len` may be up to [`super::MCAST_LEN_MAX`]: NC issues it as requests of at most
    /// `crate::noc::niu::MAX_REQUEST_BYTES`, back to back, each counted with the rest, the range
    /// checked whole here. A request costs NC ~0.47 us as an entry of its own and far less in the
    /// loop (`silicon-operating-notes.md`, "Moving L1 between tiles"), so a strip is one entry a rectangle.
    ///
    /// Word 6 may be [`super::MCAST_RUN_ACKS`]: a multicast so marked does not wait for its own
    /// acknowledgements; the next entry does, or the list's end (`docs/guide/l1-residency.md`).
    /// The next multicast waits too, one of the same run or not: two in flight from one tile can
    /// jam the NoC (`crate::noc::multicast`, `PATH_RESERVE`).
    pub const WRITE_L1_MCAST: u32 = 0x25;
    /// Another (or this) Tensix tile's L1 -> this tile's L1: `[READ_L1, x, y, from, to, len, 0,
    /// 0]`, [`WRITE_L1`]'s mirror on the reader. RISCV B reads `len` bytes at `from` in the L1 of
    /// the tile at `(x, y)` -- this tile's own, a loopback -- into its own L1 at `to`, one request
    /// through NoC #0 under its read ID, so what drains its reads (a kernel's launch, a list's
    /// end) drains it. The checks are [`WRITE_L1`]'s; the host narrows `(x, y)` to its session's
    /// tiles and `from` to the window it keeps (`docs/guide/l1-residency.md`). B's only.
    /// Only in a list entry.
    pub const READ_L1: u32 = 0x26;
    /// A channel's credit to a peer (`tt_kernels::channel`): `[CREDIT, x, y, addr, value, 0, 0,
    /// 0]`. Once every request this mover has issued under its own ID has completed -- a write's
    /// acknowledgement, a read's data -- one full-width NoC atomic increment adds `value` to the
    /// word at `addr` in the L1 of the tile at `(x, y)` (this tile's own included), and the mover
    /// waits for its response before the next entry. A write followed by an atomic is not ordered
    /// on the NoC (`docs/learnings/dataflow-compiler.md`, T7), so the wait for the acknowledgements
    /// is what puts the credit after the data it grants; a multicast run is counted before any entry
    /// not of it, so a credit after one is after its writes too. RISCV B's goes out on NoC #0, NC's on
    /// the NIU its writes do ([`super::WRITE_NOC`]); each under its own ID ([`super::TXN_CREDIT_B`],
    /// [`super::TXN_CREDIT_NC`]), returning the old value to its [`super::CREDIT_RET`]. `addr` a
    /// word inside `crate::l1::LISTED` or [`super::CREDITS`] ([`super::credit_addr`]); `(x, y)` a coordinate a Tensix tile could have
    /// (`crate::noc::grid::is_tensix_geometry`), narrowed by the host to its session's tiles; `value`
    /// not zero. Or an Ethernet tile's translated coordinate and its ring's doorbell
    /// (`crate::eth::tensix_may_credit`), NC's on NoC #1 only, as [`WRITE_L1`]'s. Prefetch reads ([`super::TXN_PREFETCH`]) are not waited for. Both movers. Only in a
    /// list entry.
    pub const CREDIT: u32 = 0x4D;
    /// Wait for credits: `[WAIT_CREDIT, addr, target, 0, ...]`. Polls the word at `addr` in this
    /// tile's L1, through a fence (the NoC writes L1 without invalidating the L0 cache), until it
    /// has reached `target`, signed modulo 2^32 as a barrier's counter, so a channel's counts may
    /// wrap. Every poll reads the streams' abort word ([`crate::dataflow::ABORT`]) as a credit wait
    /// does, so a wait that will never end is cancelled, never left running; while it waits, the
    /// mover's wait reason ([`crate::dataflow::WAIT_REASON`]) is [`crate::dataflow::CREDIT_WAIT`].
    /// `addr` a word inside `crate::l1::LISTED` or [`super::CREDITS`] ([`super::credit_addr`]).
    /// Both movers. Only in a list entry.
    pub const WAIT_CREDIT: u32 = 0x4E;
    /// The rest of a batch's data work skipped on a word in L1: `[SKIP_IF, at, bound, 0, 0, 0, 0,
    /// 0]`. B reads the word at `at` (4-aligned, inside `crate::l1::LISTED`) and, if
    /// [`crate::dataflow::dead`]`(word, bound)`, steps over every following data entry
    /// ([`super::skippable`]: a record whole, by its length, undecoded) until the next [`CB`],
    /// which runs and ends the skip, or the pair's end; any other entry under the skip is refused
    /// ([`super::error::OP`]), so a credit, a release, a barrier or a launch is never left out.
    /// The word must have landed before: the host places it in an earlier batch's gather (whose
    /// `CB` push waited for its reads), so the entry waits for nothing. A gated batch's kernels
    /// read the same word ([`crate::dataflow::gate`]) and skip their bodies, their credits kept.
    /// B's only. Only in a list entry.
    pub const SKIP_IF: u32 = 0x4C;
    /// Chunk-local inline loop: `[LOOP, reps, body_len, delta_entries, gen_step, 0, 0, 0]`,
    /// followed by `delta_entries` entries (each holding four `(packed_pos, step_i32)` pairs where
    /// `packed_pos = (entry_idx << 3) | word_idx`, `word_idx` in `1..=7`, unused slots `(0, 0)`),
    /// then `body_len` body entries, all inside one [`super::TRACE_CHUNK_ENTRIES`]-entry chunk.
    ///
    /// B runs the body `reps` times (`2..=record::MAX_EXTENT`). Before each iteration `iter > 0`,
    /// B adds `step` (wrapping) to each specified word of the body in L1 and advances top-level
    /// `KERNEL`/`LAUNCH`/`KERNEL_WAIT` generations by `gen_step`. Every iteration runs full
    /// card-side decode and bounds checks. B's only; refused inside `LOOP`, `CALL`, `PAIR_CALL`,
    /// `PAIR`, `BARRIER`, or `SKIP_IF`.
    pub const LOOP: u32 = 0x50;
    /// Run [`super::LEN`] list entries ([`super::Entry`]) from [`super::LIST`],
    /// in order. The other descriptor words are unused.
    pub const LIST: u32 = 3;
    /// As [`READ`], of exactly one tile slot ([`super::TILE_SLOT`]), transposing
    /// the tile on the way: the slot lands in [`super::SCRATCH`] and the mover
    /// writes its transpose to the destination. Only in a list entry.
    pub const READ_TRANSPOSED: u32 = 4;
    /// Set a tile's padding in L1: `[FILL, value, param, dst, 0, 0, 0, 0]` --
    /// `value` stored at every datum of the slot `dst` outside its first
    /// `param & 0xff` rows and `param >> 8` columns (each `0` meaning 32;
    /// [`super::fill::param`]). Stores only: the mover moves data and does no
    /// arithmetic -- that is the SFPU's and the Matrix Unit's. Only in a list
    /// entry.
    pub const FILL: u32 = 5;
    /// Run the tile's resident roles once: `[KERNEL, generation, a0, l0, a1,
    /// l1, a2, l2]`. The mover waits for every move before it; then, for each
    /// role `t` whose `at` is non-zero, writes `at` and `lt` to its mailbox's
    /// `PROGRAM_ADDR` and `PROGRAM_LEN` -- a program resident in the program
    /// cache (`crate::l1::PROGRAM_CACHE`) -- and then `generation` to all three
    /// `GENERATION`s (`crate::mailbox::role`), and waits until each has
    /// acknowledged it, or reports [`super::error::ROLE`] if one panics. With
    /// every `at` zero the roles run what the host staged. So a whole op, of
    /// any number of block shapes, is one list and one host round trip. Only in
    /// a list entry.
    pub const KERNEL: u32 = 6;
    /// Wait for every move before it to complete: the boundary between what
    /// were separate lists, whose entries may reuse each other's L1 slots.
    /// `[WAIT, prefetch, 0, ...]`: `prefetch` [`super::WAIT_PREFETCH`] also waits for the
    /// prefetch reads ([`super::TXN_PREFETCH`]), 0 does not; anything else is refused.
    /// Only in a list entry.
    pub const WAIT: u32 = 7;
    /// As [`READ_TRANSPOSED`], but the mover writes the tile with its column
    /// 0 copied into every column: datum `(r, c)` from `(r, 0)`. A `[rows, 1]`
    /// tensor so read is a whole tile to broadcast across a `[rows, cols]`
    /// one, element for element. Only in a list entry.
    pub const READ_BROADCAST_COL: u32 = 8;
    /// Wait until the units an op ran on have reached this point:
    /// `[BARRIER, target, x, y, wait_only, 0, 0, 0]`. The mover waits for its
    /// own moves, adds one to the counter at [`super::BARRIER_COUNTER`] in the
    /// L1 of the coordinating tile `(x, y)` by a NoC atomic increment, and
    /// polls that counter over the NoC until it reaches `target` (compared
    /// modulo 2^32, so the counter may wrap). The counter counts arrivals, so
    /// a barrier's target is every arrival before it plus its own units'.
    ///
    /// `wait_only` 1: poll without adding one. A unit that ran none of the
    /// ops since it last passed a barrier waits this way for the latest
    /// target before its next list, which orders it after those ops' writes
    /// without making it arrive at barriers it had no part in
    /// (`tt_kernels::session`). Only 0 or 1. Only in a list entry.
    ///
    /// Word 5 ([`super::BARRIER_STANDS_FOR`]): for a wait, the barriers it stands for -- in a
    /// trace, the captured ops' barriers the unit sat out -- which the profile mode's window
    /// (`TRACE_WINDOW`) counts as an arrival counts one, so every unit's count is the op's index.
    /// Zero for an arrival, at most `0xffff`.
    ///
    /// Word 6 ([`super::BARRIER_RELEASE_MODE`]), 0 or 1: 1 waits for the coordinator's release,
    /// not by polling its counter. The coordinator (the mover whose tile is `(x, y)`) waits on
    /// its own counter, then writes `target` into [`super::BARRIER_RELEASE`] of every tile of the
    /// rectangles at [`super::BARRIER_RECTS`] by NoC multicast; every other mover waits on its own
    /// [`super::BARRIER_RELEASE`], in its own L1, with no NoC traffic. The host sets it only where
    /// the coordinator reaches the target too (it arrives at that barrier, or at a later one).
    pub const BARRIER: u32 = 9;
    /// Run a list held in GDDR -- a trace (`tt_kernels::trace`):
    /// `[CALL, channel, offset, count, generation_base, barrier_base, 0, 0]`.
    /// The mover reads the `count` entries from `offset` of `channel` in
    /// chunks of [`super::TRACE_CHUNK_ENTRIES`] into [`super::TRACE_CHUNK`]
    /// and runs them as a list's, except that each `KERNEL`'s generation is
    /// offset by `generation_base` and each `BARRIER`'s target by
    /// `barrier_base`, the values a replay's run gives them. A record never
    /// spans a chunk (the capture pads with `WAIT`s), and a `CALL` inside a
    /// call is refused. Only in a list entry.
    pub const CALL: u32 = 10;
    // 0x4B was `CALL_BODY` (a layer body called from a trace's stream, layer
    // sub-traces, opt-in and slower; retired 2026-11-06 for B's image room).
    // Nothing emits it, and the decode refuses it as an unknown op.
    /// Write one word of a role's mailbox: `[POKE, address, value, 0, ...]`,
    /// the address a word of `crate::mailbox::role`'s three mailboxes. A
    /// trace's role descriptors, which the host writes for an ordinary list
    /// and cannot write during a replay. Only in a list entry.
    pub const POKE: u32 = 11;
    // 12 and 13 were `SIGNAL` and `WAIT_PEER`, the two movers' direct
    // handshake. Nothing emits them since a shared packet's credits carry
    // that ordering, and the decode refuses them.
    /// The first half of [`KERNEL`]: `[LAUNCH, generation, a0, l0, a1, l1,
    /// a2, l2]`. The mover waits for every move before it, points the roles
    /// at their programs and posts `generation`, as `KERNEL` does, and goes on
    /// to the next entry without waiting for the roles -- so it can move the
    /// next block in and the last one out while they compute (checklist
    /// 9.15). A [`KERNEL_WAIT`] collects it. Only in a list entry.
    pub const LAUNCH: u32 = 14;
    /// The second half of [`KERNEL`]: `[KERNEL_WAIT, generation, 0, ...]`.
    /// Waits until each role has acknowledged `generation`, or reports
    /// [`super::error::ROLE`] if one panics. `generation` must be the last one
    /// the mover launched: anything else is [`super::error::GENERATION`], not
    /// a wait that could never end. Only in a list entry.
    pub const KERNEL_WAIT: u32 = 15;
    /// Host memory -> L1, the card's own DMA: `[HOST_READ, host_lo,
    /// host_hi, 0, l1, len, 0, 0]`. `host` is a NoC address at the
    /// host-connected PCIe tile ([`crate::noc::niu::PCIE_HOST`]): the driver's
    /// for memory it pinned for the card (`PIN_PAGES` with `NOC_DMA`). Only
    /// the PCIe tile's two plain windows to the host are accepted
    /// ([`super::host_window`]); `host` and `l1` congruent mod 64, as a GDDR
    /// read's, and a move never crosses a 4 GiB boundary of `host`. Through
    /// NoC #0. Only in a list entry.
    pub const HOST_READ: u32 = 0x20;
    /// L1 -> host memory: `[HOST_WRITE, host_lo, host_hi, 0, l1, len, 0, 0]`,
    /// as [`HOST_READ`].
    pub const HOST_WRITE: u32 = 0x21;
    /// A row-major block into a tile slot, in L1: `[TILIZE, src, stride,
    /// dst, valid, 0, 0, 0]`, `stride` at least the valid columns' bytes. Datum `(r, c)` of the 32x32 block whose first
    /// datum is at `src`, its rows `stride` bytes apart, goes to its place in
    /// the tile's faces at `dst` (a slot's datums, past its header); datums
    /// outside the block's first `valid & 0xff` rows and `valid >> 8` columns
    /// ([`super::fill::param`], `0` meaning 32) are zero, as a host tilize
    /// pads. Waits for every move before it. Only in a list entry.
    pub const TILIZE: u32 = 0x22;
    /// A tile slot's datums into a row-major block, in L1: `[UNTILIZE, src,
    /// stride, dst, valid, 0, 0, 0]`, [`TILIZE`]'s inverse -- only the valid
    /// rows and columns are written, so a band of blocks side by side keeps
    /// its neighbours'. Waits for every move before it. Only in a list entry.
    pub const UNTILIZE: u32 = 0x23;
}

// Entry ops and record ops (`record`, from 0x10) share one numbering.
const _: () = {
    let ops = [
        op::HOST_READ,
        op::HOST_WRITE,
        op::TILIZE,
        op::UNTILIZE,
        op::WRITE_L1,
        op::WRITE_L1_MCAST,
        op::READ_L1,
        op::CREDIT,
        op::WAIT_CREDIT,
    ];
    let mut i = 0;
    while i < ops.len() {
        assert!(!record::is_record(ops[i]));
        assert!(ops[i] < record::GATHER || ops[i] > record::SCATTER_ROWS);
        i += 1;
    }
};

/// Whether `host` is in one of the PCIe tile's two windows a mover may use
/// (`PCIExpressTile/README.md`, "NoC to Host"): `0x0...` (to the host's
/// IOMMU) and `0x1000_0000_0000_0000` (through the outbound iATU, where the
/// driver's pins land). Its other windows reach the PCIe controller's own
/// configuration and serdeses, which a stray write would corrupt.
pub const fn host_window(host: u64) -> bool {
    let window = host >> 58;
    window == 0 || window == 4
}

/// [`op::FILL`]'s parameter.
pub mod fill {
    /// The parameter for a tile whose first `rows` rows and `cols` columns
    /// are data, each 1..=32.
    pub const fn param(rows: u32, cols: u32) -> u32 {
        (rows % 32) | (cols % 32) << 8
    }

    /// The valid rows (or columns) a parameter field names: `0` is 32.
    pub const fn extent(field: u32) -> u32 {
        if field == 0 {
            32
        } else {
            field
        }
    }
}

/// Where a descriptor list lives, and how many entries it may hold.
///
/// Between NC's default reset PC region (NC is not used) and the matmul
/// staging area (`tt_kernels::matmul::MATMUL_STAGE`, `0x2_0000`).
pub const LIST: u64 = 0x1_4700;
pub const LIST_MAX: u32 = 512;
/// Bytes per list entry: eight words, `[op, channel, port, offset, l1, len, 0, 0]`.
pub const ENTRY_BYTES: u64 = 32;
/// The transpose scratch slot, after the list.
pub const SCRATCH: u64 = LIST + LIST_MAX as u64 * ENTRY_BYTES;
/// Where an [`op::CALL`] streams its entries, a chunk at a time: in the free
/// L1 between the scratch slot and the data arena.
pub const TRACE_CHUNK: u64 = 0x1_9800;
/// Entries one chunk holds.
pub const TRACE_CHUNK_ENTRIES: u32 = 64;
const _: () = assert!(SCRATCH + TILE_SLOT <= 0x2_0000);

/// One tile's data mover, by core: where its image, mailbox, list ring,
/// scratch and trace chunk live. B's are this module's constants; NC's are
/// [`nc`]'s. Both speak the same protocol, so NC's mailbox is B's layout
/// moved ([`Mover::at`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Mover {
    pub core: crate::tensix::Core,
    pub image_base: u64,
    pub image_max: u64,
    pub mailbox: u64,
    pub list: u64,
    pub scratch: u64,
    pub trace_chunk: u64,
}

/// A word a mover may write with [`op::POKE`] or [`record::POKE_RUN`]: aligned, and
/// inside one of the three role mailboxes. Shared so the host's check, the entry decode
/// and the firmware's run of a record agree on what is pokeable.
pub const fn is_role_mailbox_word(address: u32) -> bool {
    let base = crate::mailbox::role::BASE;
    let end = base + 3 * crate::mailbox::role::STRIDE;
    address % 4 == 0
        && (address as u64) >= base
        && (address as u64) < end
        && (address as u64 - base) % crate::mailbox::role::STRIDE < crate::mailbox::MAILBOX_SIZE
}

impl Mover {
    /// Whether this mover runs the entry or record whose first word is `op`.
    /// The direction table both sides use: the host refuses what the firmware
    /// would, and each image compiles in only what it runs.
    ///
    /// RISCV B is the reader: it never writes GDDR -- [`op::WRITE`] and the
    /// writing records ([`record::Direction::Write`]) are its
    /// [`error::DIRECTION`], as is [`op::WRITE_L1`] -- and it keeps everything else: the control
    /// entries, the roles' launches, barriers, PCIe moves ([`op::HOST_WRITE`]
    /// included), and the reading records. RISCV NC is the writer: only
    /// [`op::WRITE`], [`op::WRITE_L1`], the writing records, [`op::WAIT`] and the credits
    /// ([`op::CB`], [`op::CREDIT`], [`op::WAIT_CREDIT`]). The packet entries ([`op::PAIR`], [`op::PAIR_CALL`],
    /// [`op::RELEASED`]) and [`op::CALL`] are B's; NC is started by B's
    /// packet, through its `SHARED` and `CALL` words, which are not entries.
    pub const fn permits(self, op: u32) -> bool {
        match self.core {
            crate::tensix::Core::B => {
                op != op::WRITE
                    && op != op::WRITE_L1
                    && op != op::WRITE_L1_MCAST
                    && op != op::CHECK_FLAGS
                    && op != op::COMPACT
                    && !matches!(record::direction(op), Some(record::Direction::Write))
            }
            _ => {
                op == op::WRITE
                    || op == op::WRITE_L1
                    || op == op::WRITE_L1_MCAST
                    || op == op::CHECK_FLAGS
                    || op == op::COMPACT
                    || op == op::WAIT
                    || op == op::CB
                    || op == op::CREDIT
                    || op == op::WAIT_CREDIT
                    || matches!(record::direction(op), Some(record::Direction::Write))
            }
        }
    }

    /// RISCV B's mover: the image at its hardwired reset PC.
    pub const B: Mover = Mover {
        core: crate::tensix::Core::B,
        image_base: IMAGE_BASE,
        image_max: IMAGE_MAX,
        mailbox: MAILBOX_BASE,
        list: LIST,
        scratch: SCRATCH,
        trace_chunk: TRACE_CHUNK,
    };
    /// RISCV NC's mover: the image at the top of L1, reached by the stub at
    /// NC's reset PC ([`nc::stub`]).
    pub const NC: Mover = Mover {
        core: crate::tensix::Core::NC,
        image_base: nc::IMAGE_BASE,
        image_max: nc::IMAGE_MAX,
        mailbox: nc::MAILBOX_BASE,
        list: nc::LIST,
        scratch: nc::SCRATCH,
        trace_chunk: nc::TRACE_CHUNK,
    };

    /// This mover's copy of mailbox word `b_word`, given as B's (one of
    /// [`SEQ`], [`DONE`], [`QUEUE_HEAD`], ...).
    pub const fn at(self, b_word: u64) -> u64 {
        b_word - MAILBOX_BASE + self.mailbox
    }
}

/// RISCV NC's mover: where its image, list ring, scratch and mailbox live.
///
/// NC's own slot, from its default reset PC (`0x1_2000`) to the mover's list
/// (`0x1_4000`), is 8 KiB, and the mover image is twice that. So the image
/// lives in the free L1 between B's mover area and the data arena
/// ([`crate::l1::NC_IMAGE`]), its list ring, scratch and trace chunk last in
/// the mailboxes, past both movers' mailboxes -- the program
/// cache keeps all of the top of L1, which a long column sum needs
/// (`step21_one_launch`) -- and NC's reset PC holds a two-instruction jump to
/// the image ([`nc::stub`]). Its reset PC is never moved:
/// ttsim refuses NC's reset-PC override (divergence row 43), and the default
/// is the same on silicon. NC fetches only from L1 on Blackhole -- no
/// instruction RAM (`BabyRISCV/README.md`) -- so the image runs in place.
pub mod nc {
    /// Where NC starts on leaving reset: the stub.
    pub const STUB_AT: u64 = crate::tensix::Core::NC.default_reset_pc() as u64;
    /// Where the image is linked and loaded: the first 4 KiB boundary past
    /// B's mover area (the stub's jump needs one), up to the data arena.
    pub const IMAGE_BASE: u64 = 0x1_A000;
    pub const IMAGE_MAX: u64 = 0x2_0000 - IMAGE_BASE;
    const _: () = assert!(
        IMAGE_BASE >= super::TRACE_CHUNK + super::TRACE_CHUNK_ENTRIES as u64 * super::ENTRY_BYTES
    );
    /// NC's list ring, as [`super::LIST`] is B's: last in the mailboxes, past
    /// both movers' mailboxes and the probes' scratch.
    pub const LIST: u64 = crate::mailbox::MAILBOX_BASE + 0x3A00;
    const _: () = assert!(
        LIST >= crate::mailbox::DUMP
            + (crate::mailbox::DUMP_MAX_ROWS * crate::mailbox::DUMP_ROW_WORDS * 4) as u64
    );
    /// NC's transpose scratch slot, as [`super::SCRATCH`] is B's.
    pub const SCRATCH: u64 = LIST + super::LIST_MAX as u64 * super::ENTRY_BYTES;
    /// Where NC's `CALL`s stream their entries, as [`super::TRACE_CHUNK`].
    pub const TRACE_CHUNK: u64 = SCRATCH + super::TILE_SLOT.next_multiple_of(256);
    /// The end of what NC's mover uses.
    pub const END: u64 = TRACE_CHUNK + super::TRACE_CHUNK_ENTRIES as u64 * super::ENTRY_BYTES;
    /// NC's entry log ([`super::nc_log`]), in a `profile` image: NC's scratch slot, which NC
    /// never uses (a transform, the slot's one use, is B's alone: `Mover::permits`).
    pub const LOG: u64 = SCRATCH;
    /// Words of [`LOG`], its two header words included.
    pub const LOG_WORDS: u32 = (super::TILE_SLOT.next_multiple_of(256) / 4) as u32;
    const _: () = assert!(LOG + LOG_WORDS as u64 * 4 <= TRACE_CHUNK);
    /// NC's mover mailbox: B's layout ([`super::SEQ`] and on, offset by
    /// `MAILBOX_BASE - super::MAILBOX_BASE`), one page after B's.
    pub const MAILBOX_BASE: u64 = super::MAILBOX_BASE + 0x1000;
    const _: () = assert!(END <= crate::mailbox::MAILBOX_REGION_END);
    const _: () = assert!(STUB_AT + 8 <= super::LIST);

    /// The two instructions at [`STUB_AT`]: `lui t0, %hi(target)` and
    /// `jalr x0, %lo(target)(t0)`, for a `target` that is a multiple of 4 KiB
    /// (so the low part is 0).
    pub const fn stub(target: u64) -> [u32; 2] {
        assert!(target % 0x1000 == 0 && target < 1 << 31);
        let lui_t0 = (target as u32) | (5 << 7) | 0x37;
        let jalr_x0_t0 = (5 << 15) | 0x67;
        [lui_t0, jalr_x0_t0]
    }
}

/// What RISCV B did between its barriers, in a `profile` image ([`trace_mode::TOTALS`]): one row a
/// barrier in [`BATCH_LOG`], of sums it kept in its own RAM. Sums do not outrun a buffer as stamps do.
/// A record pays two clock reads for its own sum, and with [`trace_mode::ENTRIES`] every entry the sums
/// time by what it is ([`b_totals::of_entry`]) does; what B does to add them up falls between
/// entries, in no sum. Word 0 counts the rows and word 1 the
/// rows that did not fit; the host zeroes both when it reads them.
pub mod b_totals {
    /// One of a row's sums, in the order they lie in it. All but the last are tile cycles of which
    /// none is in two sums, nor in an entry the `OPS` mode stamps.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub enum What {
        /// Waiting for its reads to land, before an entry that needs them.
        Land = 0,
        /// Waiting for room under its cap of reads in flight: the memory is behind.
        Room = 1,
        /// Crediting other tiles, and waiting for their credits (with the prefetch it issues
        /// meanwhile).
        Credits = 2,
        /// Copying words within its L1.
        Copy = 3,
        /// Rearranging tiles value by value as it reads them.
        Rearrange = 4,
        /// Its other loops over a tile: fills, picks, tilizing.
        Loops = 5,
        /// Finding the NoC's command register still busy with its last request, before it could
        /// issue the next: the network is behind, under the cap of reads in flight. Not the
        /// read-back after a request, which only a clock around every one would tell.
        Register = 6,
        /// In a [`super::op::RELEASED`], for results NC has not written out yet: it, or the memory it
        /// writes to, is behind.
        Written = 7,
        /// In a [`super::op::RELEASED`], for results the compute cores have not packed yet
        /// (`crate::dataflow::Release::Packed`): they are behind. Right after [`What::Written`]: the
        /// mover adds one for it.
        Packed = 8,
        /// From here to [`What::Singles`], each entry's own time by what it is ([`of_entry`]), less
        /// what the sums above count inside it. A record's always, from its header read to its end;
        /// the others' only with [`super::trace_mode::ENTRIES`], from reading the entry out of the
        /// list to its end. A [`super::record::GATHER`]: expanding it and issuing its moves.
        Gather = 9,
        /// A [`super::record::SELECT_ROWS`].
        Select = 10,
        /// A [`super::record::GATHER_INDEXED`].
        Indexed = 11,
        /// Any other record B expands (`READ_RUN`, `FILL_PAD`).
        Records = 12,
        /// A GDDR read of its own (`READ`, and the tile rearranged as it is read, less
        /// [`What::Rearrange`]).
        Reads = 13,
        /// A move between L1s of its own (`READ_L1`).
        L1 = 14,
        /// A copy, fill, pick or tilizing of its own, less [`What::Copy`] and [`What::Loops`]: its
        /// decode, checks and fences.
        Copies = 15,
        /// Every other entry neither stamped nor in the sums above: credits, releases, and the
        /// like, less [`What::Credits`], [`What::Written`] and [`What::Packed`].
        Singles = 16,
        /// Not cycles: the words [`What::Copy`] copied.
        Words = 17,
    }
    /// How many sums a row has, and how many of them are cycles.
    pub const COUNT: usize = 18;
    pub const CYCLES: usize = 17;
    /// The first of the sums an entry's own time goes to ([`of_entry`]); they run to [`CYCLES`].
    pub const ENTRIES: usize = What::Gather as usize;

    /// The sum an entry headed by `op` adds its own time to, or `None` for one whose time is told
    /// otherwise: the entries the `OPS` mode stamps ([`super::trace_mode::ops_stamped`]), a
    /// `PAIR_CALL` and a `WAIT` (which stamp their waits inside them), and a `CALL` or `PAIR`.
    pub const fn of_entry(op: u32) -> Option<What> {
        use super::{op, record};
        if super::trace_mode::ops_stamped(op) {
            return None;
        }
        Some(match op {
            record::GATHER => What::Gather,
            record::SELECT_ROWS => What::Select,
            record::GATHER_INDEXED => What::Indexed,
            op::PAIR_CALL | op::PAIR | op::WAIT | op::CALL => return None,
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => What::Reads,
            op::READ_L1 | op::WRITE_L1 | op::WRITE_L1_MCAST => What::L1,
            op::COPY_WORDS
            | op::COPY_HALFWORDS
            | op::FILL_HALFWORDS
            | op::FILL
            | op::INDEX_PICK
            | op::TILIZE
            | op::UNTILIZE => What::Copies,
            o if record::is_record(o) => What::Records,
            _ => What::Singles,
        })
    }
    pub const HEADER_WORDS: u32 = 2;
    /// The barriers the replay had passed (with [`SAT_OUT`]), the clock when the row began (the last
    /// barrier's entry done: its release, or under split barriers B's arrival there), the clock
    /// when B reached this one, the sums, then [`WAITED`].
    pub const ROW_WORDS: u32 = 3 + COUNT as u32 + 2;
    /// Under split barriers, the row's words from this one: the clocks when B began and ended its
    /// deferred wait for the last barrier ([`super::SPLIT_WAIT`]), each read before its stamp;
    /// both 0 where it made none. What the row's op ran before the wait, it ran under that
    /// barrier. The sums go on through the wait: the row holds all its op's work.
    pub const WAITED: u32 = 3 + COUNT as u32;
    pub const ROWS: u32 = (super::BATCH_LOG_WORDS - HEADER_WORDS) / ROW_WORDS;
    /// In a row's first word: B only waited here, for barriers of ops it had no share of.
    pub const SAT_OUT: u32 = 1 << 31;

    pub const fn row(k: u32) -> u64 {
        super::BATCH_LOG + 4 * (HEADER_WORDS + k * ROW_WORDS) as u64
    }
}

/// RISCV NC's entry log, in a `profile` image ([`nc::LOG`]): when B has armed it for a pair
/// ([`trace_mode::NC_LOG`]), NC records when it began each entry of the pair's writer section, so
/// the host can tell what a writer waited for, entry by entry, without the timestamper (whose
/// stream is B's). Word 0 is the record words used after the header, word 1 the records that did
/// not fit; the host zeroes both when it reads the log (`tt_kernels::session`).
///
/// A record is one word, a tag ([`tag`]: a kind in bits 4..8 and an argument in bits 0..4) in bits
/// 24..32 and bits [`CLOCK_SHIFT`].. of the tile's counter in bits 0..24, so 2^26 cycles (~50 ms)
/// pass before the field wraps. An [`ANCHOR`] is followed by one more word, the counter's low
/// word, from which the host places the records after it: one starts each list NC runs with the
/// log armed, and another comes before any record more than [`REANCHOR_CYCLES`] after the last.
/// A record's entry ends where the next record begins. Consecutive records of one tag that
/// [`coalesces`] keep only the first.
pub mod nc_log {
    /// The first word of the records.
    pub const HEADER_WORDS: u32 = 2;
    /// The counter's bits a record drops.
    pub const CLOCK_SHIFT: u32 = 2;
    /// The bits of a record's time.
    pub const CLOCK_MASK: u32 = (1 << 24) - 1;
    /// Cycles after the last record past which NC anchors again: half the field's span.
    pub const REANCHOR_CYCLES: u32 = 1 << (24 + CLOCK_SHIFT - 1);

    /// A list began (argument 0), or a record would have come too long after the last (1): the
    /// next word is the counter's low word.
    pub const ANCHOR: u32 = 0;
    /// A `CB` entry; the argument is `stream << 2 | action` (`crate::dataflow::Stream`, `Action`).
    pub const CB: u32 = 1;
    /// A `WAIT_CREDIT`; the argument its word ([`super::credit_index`]).
    pub const WAIT_CREDIT: u32 = 2;
    /// A `CREDIT`; the argument its word on the target ([`super::credit_index`]).
    pub const CREDIT: u32 = 3;
    /// `WRITE_L1_MCAST` requests: one of a run (`MCAST_RUN_ACKS`), argument 0; a lone one (a
    /// credit word's copy), 1.
    pub const MCAST: u32 = 4;
    /// Counting a multicast run's acknowledgements, before an entry not of it or at a list's end.
    pub const SETTLE: u32 = 5;
    /// A write: `WRITE`, `WRITE_L1` or a write record (a scatter).
    pub const WRITE: u32 = 6;
    /// Any other entry.
    pub const OTHER: u32 = 7;
    /// The list's end: its writes landed.
    pub const END: u32 = 15;

    /// A record's tag.
    pub const fn tag(kind: u32, arg: u32) -> u32 {
        (kind & 0xf) << 4 | (arg & 0xf)
    }

    /// A record: `tag` at the counter's low word `clock`.
    pub const fn record(tag: u32, clock: u32) -> u32 {
        tag << 24 | ((clock >> CLOCK_SHIFT) & CLOCK_MASK)
    }

    /// A record's tag.
    pub const fn tag_of(record: u32) -> u32 {
        record >> 24
    }

    /// A tag's kind.
    pub const fn kind(tag: u32) -> u32 {
        tag >> 4
    }

    /// A tag's argument.
    pub const fn arg(tag: u32) -> u32 {
        tag & 0xf
    }

    /// Whether a record of `tag` straight after one of the same tag is left out: the requests of
    /// one multicast or one scatter, and other entries; never a credit or a wait.
    pub const fn coalesces(tag: u32) -> bool {
        matches!(kind(tag), MCAST | WRITE | OTHER)
    }

    /// The tag NC logs for an entry whose first words are `w`.
    pub const fn tag_for(w: &[u32; 8]) -> u32 {
        use super::{op, record};
        match w[0] {
            op::CB => tag(CB, (w[1] & 3) << 2 | (w[2] & 3)),
            op::WAIT_CREDIT => tag(WAIT_CREDIT, super::credit_index(w[1])),
            op::CREDIT => tag(CREDIT, super::credit_index(w[3])),
            op::WRITE_L1_MCAST => tag(MCAST, (w[6] != super::MCAST_RUN_ACKS) as u32),
            op::WRITE | op::WRITE_L1 => tag(WRITE, 0),
            o if matches!(record::direction(o), Some(record::Direction::Write)) => tag(WRITE, 0),
            _ => tag(OTHER, 0),
        }
    }
}

/// One FP32 32x32 tile as it is stored on the device: the 16-byte header
/// (zero, as `tt_layout` writes it), 1024 datums in face order, and padding to
/// a multiple of [`crate::dram::ALIGN`] -- so every slot is 64-byte aligned
/// wherever it sits, and any slot may be copied to any other under the C64
/// read rule (divergence row 64). [`crate::format::TileFormat::slot_bytes`] of FP32: 4,160.
pub const TILE_SLOT: u64 = crate::format::TileFormat::FP32.slot_bytes();
/// BF16's 1024 two-byte datums plus header, rounded to 64-byte slot alignment: 2,112.
pub const BF16_TILE_SLOT: u64 = crate::format::TileFormat::BF16.slot_bytes();
const _: () = assert!(TILE_SLOT == 4160 && BF16_TILE_SLOT == 2112);
/// Where a tile's datums start within its slot.
pub const TILE_DATA: u64 = 16;
const _: () = assert!(TILE_SLOT % crate::dram::ALIGN == 0);
const _: () = assert!(TILE_DATA + 4096 <= TILE_SLOT);

/// Most delta entries a [`op::LOOP`] header may carry (4 `(pos, step)` pairs per entry).
pub const LOOP_DELTA_ENTRIES_MAX: u32 = 8;
/// `(packed_pos, step_i32)` pairs stored in one [`op::LOOP`] delta entry (8 words).
pub const LOOP_DELTAS_PER_ENTRY: usize = 4;

/// Pack `(entry_idx, word_idx)` for a [`op::LOOP`] delta slot (`word_idx` must be in `1..=7`).
pub const fn loop_delta_pos(entry_idx: u32, word_idx: u32) -> u32 {
    (entry_idx << 3) | (word_idx & 7)
}

/// Unpack a [`op::LOOP`] delta position into `(entry_idx, word_idx)`.
pub const fn loop_delta_unpack(pos: u32) -> (usize, usize) {
    ((pos >> 3) as usize, (pos & 7) as usize)
}

/// Build an [`op::LOOP`] header word array.
pub const fn loop_header(count: u32, body_len: u32, delta_entries: u32, gen_step: u32) -> [u32; 8] {
    [op::LOOP, count, body_len, delta_entries, gen_step, 0, 0, 0]
}

/// Total entries consumed by an [`op::LOOP`] block (`1 + delta_entries + body_len`), or `None`
/// if its header is malformed or exceeds [`TRACE_CHUNK_ENTRIES`].
pub const fn loop_span(header: [u32; 8]) -> Option<usize> {
    if header[0] != op::LOOP {
        return None;
    }
    let body_len = header[2];
    let delta_entries = header[3];
    if body_len == 0 || delta_entries > LOOP_DELTA_ENTRIES_MAX {
        return None;
    }
    let total = 1u32 + delta_entries + body_len;
    if total > TRACE_CHUNK_ENTRIES {
        return None;
    }
    Some(total as usize)
}

/// Entries consumed by the entry or compound block starting at `header`: for [`op::LOOP`],
/// its header + deltas + body (when valid); otherwise `record::len(header[0]).max(1)`.
pub const fn entry_span(header: [u32; 8]) -> usize {
    if header[0] == op::LOOP {
        match loop_span(header) {
            Some(n) => n,
            None => 1,
        }
    } else {
        let n = record::len(header[0]);
        if n > 1 {
            n
        } else {
            1
        }
    }
}

/// Whether `op` is forbidden inside an [`op::LOOP`] body (control-flow nesting or global sync).
pub const fn loop_forbidden_in_body(op: u32) -> bool {
    matches!(
        op,
        op::LOOP | op::CALL | op::PAIR_CALL | op::PAIR | op::BARRIER | op::SKIP_IF
    )
}

/// Validate an [`op::LOOP`] block at the front of `entries` (header, deltas, and body alignment /
/// permitted ops). Returns `(reps, delta_entries, body_len, gen_step)`.
pub fn validate_loop(entries: &[[u32; 8]]) -> Result<(u32, usize, usize, u32), u32> {
    let header = *entries.first().ok_or(error::LENGTH)?;
    if header[0] != op::LOOP {
        return Err(error::OP);
    }
    if header[5..].iter().any(|&v| v != 0) {
        return Err(error::OP);
    }
    let reps = header[1];
    let body_len = header[2] as usize;
    let delta_entries = header[3] as usize;
    let gen_step = header[4];
    if !(2..=record::MAX_EXTENT).contains(&reps) {
        return Err(error::RANGE);
    }
    if header[3] > LOOP_DELTA_ENTRIES_MAX || body_len == 0 {
        return Err(error::LENGTH);
    }
    let total = 1 + delta_entries + body_len;
    if total > TRACE_CHUNK_ENTRIES as usize || total > entries.len() {
        return Err(error::LENGTH);
    }
    for d in &entries[1..1 + delta_entries] {
        for pair in d.chunks_exact(2) {
            let (pos, step) = (pair[0], pair[1]);
            if pos == 0 && step == 0 {
                continue;
            }
            let (entry_idx, word_idx) = loop_delta_unpack(pos);
            if word_idx == 0 || entry_idx >= body_len {
                return Err(error::RANGE);
            }
        }
    }
    let body = &entries[1 + delta_entries..total];
    let mut k = 0;
    while k < body_len {
        let head = body[k][0];
        if loop_forbidden_in_body(head) {
            return Err(error::OP);
        }
        if !Mover::B.permits(head) {
            return Err(error::DIRECTION);
        }
        let n = record::len(head).max(1);
        if k + n > body_len {
            return Err(error::LENGTH);
        }
        k += n;
    }
    Ok((reps, delta_entries, body_len, gen_step))
}

/// Expand an [`op::LOOP`] block at the front of `entries` iteration by iteration, calling
/// `emit(entry, gen_offset)` for each body entry across all `reps` iterations. Returns the total
/// entries consumed (`1 + delta_entries + body_len`).
pub fn expand_loop(
    entries: &[[u32; 8]],
    mut emit: impl FnMut([u32; 8], u32) -> Result<(), u32>,
) -> Result<usize, u32> {
    let (reps, delta_entries, body_len, gen_step) = validate_loop(entries)?;
    let total = 1 + delta_entries + body_len;
    let mut body = [[0u32; 8]; TRACE_CHUNK_ENTRIES as usize];
    body[..body_len].copy_from_slice(&entries[1 + delta_entries..total]);
    let deltas = &entries[1..1 + delta_entries];
    for iter in 0..reps {
        if iter > 0 {
            for d in deltas {
                for pair in d.chunks_exact(2) {
                    let (pos, step) = (pair[0], pair[1]);
                    if pos == 0 && step == 0 {
                        continue;
                    }
                    let (entry_idx, word_idx) = loop_delta_unpack(pos);
                    body[entry_idx][word_idx] = body[entry_idx][word_idx].wrapping_add(step);
                }
            }
        }
        let gen_off = iter.wrapping_mul(gen_step);
        for e in &body[..body_len] {
            emit(*e, gen_off)?;
        }
    }
    Ok(total)
}

/// Whether B may step over an entry headed `op` while an [`op::SKIP_IF`] holds: a move into its
/// own L1 or a copy inside it (no credit, release, barrier, launch, write or call), or such a
/// record, skipped whole by [`record::len`]. Everything else under a skip is refused.
pub const fn skippable(op: u32) -> bool {
    matches!(
        op,
        op::READ
            | op::READ_TRANSPOSED
            | op::READ_BROADCAST_COL
            | op::READ_L1
            | op::FILL
            | op::FILL_HALFWORDS
            | op::COPY_WORDS
            | op::COPY_HALFWORDS
            | op::INDEX_PICK
            | record::GATHER
            | record::GATHER_INDEXED
            | record::READ_RUN
            | record::SELECT_ROWS
    )
}

/// The datum index of tile position `(row, col)` in the face order `tt_layout`
/// and the packer use: four 16x16 faces, `[0 1; 2 3]`, each row-major.
pub const fn face_index(row: usize, col: usize) -> usize {
    ((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + (col % 16)
}

/// A decoded list entry: a move ([`Descriptor`], possibly a transposed tile
/// read), or element-wise compute on tiles in L1.
/// What the mover does to a tile it reads before anything else sees it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Transform {
    /// Nothing: the bytes land where the descriptor says.
    None,
    /// [`op::READ_TRANSPOSED`].
    Transpose,
    /// [`op::READ_BROADCAST_COL`].
    BroadcastCol0,
}

/// [`op::INDEX_PICK`]'s last word: a datum of `bytes` (2 or 4), `columns` index columns and
/// `tiles` source tiles (each 1..=32).
pub const fn index_pick_flags(bytes: u32, columns: u32, tiles: u32) -> u32 {
    bytes | columns << 8 | tiles << 16
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Entry {
    /// [`op::SKIP_IF`]: the word at `at` read against `bound`.
    SkipIf { at: u32, bound: u32 },
    IndexPick {
        indices: u32,
        source: u32,
        output: u32,
        bound: u32,
        first: u32,
        rows: u32,
        bytes: u32,
        /// Index columns, each picking into the output's same column (1..=32).
        columns: u32,
        /// The source's consecutive tiles (1..=32).
        tiles: u32,
    },
    CopyWords {
        src: u32,
        dst: u32,
        count: u32,
        src_stride: u32,
        dst_stride: u32,
        /// Times the `count` copies run (1 for a plain copy), each from `src_rep` and
        /// `dst_rep` bytes past the one before.
        reps: u32,
        src_rep: u32,
        dst_rep: u32,
        halfwords: bool,
    },
    Released {
        target: u16,
        which: crate::dataflow::Release,
    },
    Buffer {
        stream: crate::dataflow::Stream,
        action: crate::dataflow::Action,
        capacity: u16,
    },
    PairCall {
        reader: [u32; 3],
        writer: [u32; 3],
        capacity: u16,
    },
    Move {
        descriptor: Descriptor,
        transform: Transform,
    },
    /// [`op::WRITE_L1_MCAST`]: [`Entry::L1Write`] to every tile of `start..=end`.
    L1Multicast {
        start: (u8, u8),
        end: (u8, u8),
        to: u32,
        from: u32,
        len: u32,
        /// Its acknowledgements left to the next entry ([`MCAST_RUN_ACKS`]).
        run: bool,
    },
    /// [`op::WRITE_L1`]: `len` bytes of this tile's L1 at `from` to `to` in the L1 of `(x, y)`.
    L1Write {
        x: u8,
        y: u8,
        to: u32,
        from: u32,
        len: u32,
    },
    /// [`op::CREDIT`]: add `value` to the word at `addr` in the L1 of `(x, y)`.
    Credit { x: u8, y: u8, addr: u32, value: u32 },
    /// [`op::WAIT_CREDIT`]: wait until the word at `addr` in this tile's L1 reaches `target`.
    WaitCredit { addr: u32, target: u32 },
    /// [`op::READ_L1`]: `len` bytes at `from` in the L1 of `(x, y)` to `to` in this tile's.
    L1Read {
        x: u8,
        y: u8,
        from: u32,
        to: u32,
        len: u32,
    },
    /// [`op::FILL`].
    Fill {
        value: u32,
        /// The valid region ([`fill::param`]).
        param: u32,
        dst: u32,
        halfwords: bool,
    },
    /// [`op::KERNEL`]: point each role at its program, if named, post
    /// `generation`, and wait for it.
    Kernel {
        generation: u32,
        /// Per role, `(address, words)` of a resident program, or `(0, 0)`.
        programs: [(u32, u32); 3],
    },
    /// [`op::WAIT`]; `prefetch`, whether it also drains [`TXN_PREFETCH`].
    Wait { prefetch: bool },
    /// [`op::BARRIER`]: `arrive` false is its wait-only form; `release`, word 6.
    Barrier {
        target: u32,
        x: u8,
        y: u8,
        arrive: bool,
        release: bool,
    },
    /// [`op::CALL`]: run `count` entries from GDDR.
    Call {
        channel: u32,
        offset: u32,
        count: u32,
        generation_base: u32,
        barrier_base: u32,
    },
    /// [`op::POKE`]: one role-mailbox word.
    Poke { address: u32, value: u32 },
    /// Device-generated domain flags, checked by the writer before scatter.
    CheckFlags { slot: u32, rows: u32, cols: u32 },
    /// [`op::COMPACT`].
    Compact(crate::compact::Compact),
    /// [`op::LAUNCH`]: [`Entry::Kernel`] without the wait.
    Launch {
        generation: u32,
        programs: [(u32, u32); 3],
    },
    /// [`op::KERNEL_WAIT`]: the wait.
    KernelWait { generation: u32 },
    /// [`op::HOST_READ`] and [`op::HOST_WRITE`]. The address in two words, not
    /// a `u64`: a `u64` would raise every `Entry`'s alignment to 8.
    Host {
        write: bool,
        host_lo: u32,
        host_hi: u32,
        l1: u32,
        len: u32,
    },
    /// [`op::TILIZE`] (`tilize`) and [`op::UNTILIZE`]: `block` is the
    /// row-major side, `slot` the tile's datums.
    Tilize {
        tilize: bool,
        block: u32,
        stride: u32,
        slot: u32,
        valid: u32,
    },
}

impl Entry {
    /// [`Entry::decode`] of an [`op::READ_L1`] or [`op::WRITE_L1`] (`w[0]` is one of them): what the
    /// mover's own `READ_L1` path runs before its request, so the two refuse alike.
    #[inline(always)]
    pub fn decode_l1(w: [u32; 8]) -> Result<Self, u32> {
        // The same five words: the remote address third, the local fourth.
        let (x, y, to, from, len) = (w[1], w[2], w[3], w[4], w[5]);
        if len == 0 || len > crate::noc::niu::MAX_REQUEST_BYTES || w[6] != 0 || w[7] != 0 {
            return Err(error::LENGTH);
        }
        if w[0] == op::WRITE_L1
            && x <= 0x3f
            && y <= 0x3f
            && crate::noc::grid::is_ethernet_translated(x as u8, y as u8)
        {
            // Into an Ethernet tile's ring TX slots only
            // (`crate::eth::tensix_may_write`); only NC on NoC #1 sends it.
            if from % 16 != to % 16
                || !crate::l1::LISTED.contains(from as u64, len as u64)
                || !crate::eth::tensix_may_write(to as u64, len as u64)
            {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::L1Write {
                x: x as u8,
                y: y as u8,
                to,
                from,
                len,
            });
        }
        if x > 0x3f || y > 0x3f || !crate::noc::grid::is_tensix_geometry(x as u8, y as u8) {
            return Err(error::RANGE);
        }
        if from % 16 != to % 16
            || !crate::l1::LISTED.contains(from as u64, len as u64)
            || !crate::l1::LISTED.contains(to as u64, len as u64)
        {
            return Err(error::ALIGNMENT);
        }
        Ok(if w[0] == op::READ_L1 {
            Entry::L1Read {
                x: x as u8,
                y: y as u8,
                from: to,
                to: from,
                len,
            }
        } else {
            Entry::L1Write {
                x: x as u8,
                y: y as u8,
                to,
                from,
                len,
            }
        })
    }

    /// Decode entry words against the `usable` mask. A transposed read must be
    /// exactly one slot into a 16-aligned L1 slot inside L1.
    /// Decode entry words against the `usable` mask. A transposed read must be
    /// exactly one slot into a 16-aligned L1 slot inside L1.
    #[inline(always)]
    pub fn decode(usable: u32, w: [u32; 8]) -> Result<Self, u32> {
        if w[0] == op::CHECK_FLAGS {
            let (slot, rows, cols) = (w[1], w[2], w[3]);
            if !(1..=32).contains(&rows)
                || !(1..=32).contains(&cols)
                || w[4..].iter().any(|&v| v != 0)
            {
                return Err(error::OP);
            }
            if slot % 16 != 0
                || (slot as u64) < crate::l1::LISTED.base
                || slot as u64 + TILE_SLOT > crate::l1::LISTED.end
            {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::CheckFlags { slot, rows, cols });
        }
        if w[0] == op::COMPACT {
            return crate::compact::Compact::decode(w).map(Entry::Compact);
        }
        // The hot path first: a plain read or write is most of every list
        // (`silicon_perf::mover_read_shapes` times it per entry).
        if w[0] == op::READ || w[0] == op::WRITE {
            return Descriptor::decode(usable, w[0], w[1], w[2], w[3], w[4], w[5]).map(
                |descriptor| Entry::Move {
                    descriptor,
                    transform: Transform::None,
                },
            );
        }
        if matches!(w[0], op::COPY_WORDS | op::COPY_HALFWORDS) {
            let reps = match w[6] {
                0 if w[7] == 0 => 1,
                0 => return Err(error::OP),
                2..=op::COPY_REPS_MAX => w[6],
                _ => return Err(error::LENGTH),
            };
            if w[3] == 0 || w[3] > 1024 {
                return Err(error::LENGTH);
            }
            let (src_rep, dst_rep) = (w[7] & 0xffff, w[7] >> 16);
            let width = if w[0] == op::COPY_HALFWORDS { 2 } else { 4 };
            for (at, stride, step) in [(w[1], w[4], src_rep), (w[2], w[5], dst_rep)] {
                let end = (at as u64)
                    .checked_add(((reps - 1) as u64) * (step as u64))
                    .and_then(|v| v.checked_add(((w[3] - 1) as u64) * (stride as u64)))
                    .and_then(|v| v.checked_add(width as u64));
                let Some(end) = end else {
                    return Err(error::ALIGNMENT);
                };
                if (at | stride | step) % width != 0
                    || (at as u64) < crate::l1::LISTED.base
                    || end > crate::l1::LISTED.end
                {
                    return Err(error::ALIGNMENT);
                }
            }
            return Ok(Self::CopyWords {
                src: w[1],
                dst: w[2],
                count: w[3],
                src_stride: w[4],
                dst_stride: w[5],
                reps,
                src_rep,
                dst_rep,
                halfwords: width == 2,
            });
        }
        if w[0] == op::WRITE_L1_MCAST {
            let (to, from, len) = (w[3], w[4], w[5]);
            let [x0, y0, x1, y1] = w[1].to_le_bytes();
            if len == 0
                || len > MCAST_LEN_MAX
                || w[2] != 0
                || w[6] & !MCAST_RUN_ACKS != 0
                || w[7] != 0
            {
                return Err(error::LENGTH);
            }
            if x0 > x1 || y0 > y1 {
                return Err(error::RANGE);
            }
            let mut x = x0;
            while x <= x1 {
                // Rows are a range, so the two corner rows bound every tile's.
                if !crate::noc::grid::is_tensix_geometry(x, y0)
                    || !crate::noc::grid::is_tensix_geometry(x, y1)
                {
                    return Err(error::RANGE);
                }
                x += 1;
            }
            // Or one op-level credit word's 16 bytes to another's ([`CREDITS`]): a sender's count
            // set in its readers' ready words (`tt_kernels::tile_op::multicast`).
            let credit = |a: u32| {
                a as u64 >= CREDITS
                    && a as u64 + 16 <= CREDITS_END
                    && (a as u64 - CREDITS) % 16 == 0
            };
            let listed = crate::l1::LISTED.contains(from as u64, len as u64)
                && crate::l1::LISTED.contains(to as u64, len as u64);
            if from % 16 != to % 16 || !(listed || (len == 16 && credit(from) && credit(to))) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::L1Multicast {
                start: (x0, y0),
                end: (x1, y1),
                to,
                from,
                len,
                run: w[6] == MCAST_RUN_ACKS,
            });
        }
        if w[0] == op::CREDIT {
            let (x, y, addr, value) = (w[1], w[2], w[3], w[4]);
            if w[5..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            if value == 0 {
                return Err(error::LENGTH);
            }
            if x <= 0x3f && y <= 0x3f && crate::noc::grid::is_ethernet_translated(x as u8, y as u8)
            {
                // An Ethernet tile's ring doorbell, its one creditable word
                // (`crate::eth::tensix_may_credit`); only NC on NoC #1 sends it.
                if !crate::eth::tensix_may_credit(addr as u64) {
                    return Err(error::ALIGNMENT);
                }
                return Ok(Entry::Credit {
                    x: x as u8,
                    y: y as u8,
                    addr,
                    value,
                });
            }
            if x > 0x3f || y > 0x3f || !crate::noc::grid::is_tensix_geometry(x as u8, y as u8) {
                return Err(error::RANGE);
            }
            if !credit_addr(addr) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Credit {
                x: x as u8,
                y: y as u8,
                addr,
                value,
            });
        }
        if w[0] == op::WAIT_CREDIT {
            let (addr, target) = (w[1], w[2]);
            if w[3..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            if !credit_addr(addr) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::WaitCredit { addr, target });
        }
        if w[0] == op::WRITE_L1 || w[0] == op::READ_L1 {
            return Self::decode_l1(w);
        }
        if w[0] == op::INDEX_PICK {
            let (bytes, columns, tiles) = (
                w[7] & 0xff,
                ((w[7] >> 8) & 0xff).max(1),
                ((w[7] >> 16) & 0xff).max(1),
            );
            if w[4] == 0
                || w[4] > i32::MAX as u32
                || w[5] >= w[4]
                || w[5] % 32 != 0
                || w[6] == 0
                || w[6] > 32
                || !matches!(bytes, 2 | 4)
                || columns > 32
                || tiles > 32
                || w[7] >> 24 != 0
            {
                return Err(error::LENGTH);
            }
            let slot = if bytes == 2 {
                BF16_TILE_SLOT
            } else {
                TILE_SLOT
            };
            for (at, len) in [(w[1], TILE_SLOT), (w[2], slot * tiles as u64), (w[3], slot)] {
                if at % 64 != 0
                    || (at as u64) < crate::l1::LISTED.base
                    || at as u64 + len > crate::l1::LISTED.end
                {
                    return Err(error::ALIGNMENT);
                }
            }
            return Ok(Self::IndexPick {
                indices: w[1],
                source: w[2],
                output: w[3],
                bound: w[4],
                first: w[5],
                rows: w[6],
                bytes,
                columns,
                tiles,
            });
        }
        if w[0] == op::RELEASED {
            let which = crate::dataflow::Release::decode(w[2]).ok_or(error::OP)?;
            if w[1] > u16::MAX as u32 || w[3..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Released {
                target: w[1] as u16,
                which,
            });
        }
        if w[0] == op::CB {
            let action = crate::dataflow::Action::decode(w[2]).ok_or(error::OP)?;
            let stream = crate::dataflow::Stream::decode(w[1]).ok_or(error::OP)?;
            if w[3] == 0 || w[3] >= 0x8000 || w[4..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Buffer {
                stream,
                action,
                capacity: w[3] as u16,
            });
        }
        if w[0] == op::PAIR_CALL {
            if w[7] == 0 || w[7] >= 0x8000 {
                return Err(error::OP);
            }
            for stream in [&w[1..4], &w[4..7]] {
                let stream_end = stream[1] as u64 + stream[2] as u64 * ENTRY_BYTES;
                if stream[0] >= crate::dram::CHANNELS as u32
                    || usable & (1 << stream[0]) == 0
                    || stream[1] % ENTRY_BYTES as u32 != 0
                    || stream[2] == 0
                    || stream_end > crate::dram::CHANNEL_BYTES
                {
                    return Err(error::RANGE);
                }
            }
            return Ok(Entry::PairCall {
                reader: [w[1], w[2], w[3]],
                writer: [w[4], w[5], w[6]],
                capacity: w[7] as u16,
            });
        }
        let transform = match w[0] {
            op::READ_TRANSPOSED => Transform::Transpose,
            op::READ_BROADCAST_COL => Transform::BroadcastCol0,
            _ => Transform::None,
        };
        if transform != Transform::None {
            if w[5] as u64 != TILE_SLOT || w[4] % 16 != 0 {
                return Err(error::LENGTH);
            }
            // The NoC half lands in the scratch slot, 64-aligned; check it so.
            let d = Descriptor::decode(usable, op::READ, w[1], w[2], w[3], SCRATCH as u32, w[5])?;
            if w[4] as u64 + TILE_SLOT > crate::tensix::L1_SIZE {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Move {
                descriptor: Descriptor { l1: w[4], ..d },
                transform,
            });
        }
        if w[0] == op::LIST {
            return Err(error::OP);
        }
        if w[0] == op::KERNEL_WAIT {
            if w[1] == 0 || w[2..].iter().any(|&v| v != 0) {
                return Err(if w[1] == 0 {
                    error::GENERATION
                } else {
                    error::OP
                });
            }
            return Ok(Entry::KernelWait { generation: w[1] });
        }
        if w[0] == op::KERNEL || w[0] == op::LAUNCH {
            // Zero is what a resident runner reads as "not resident".
            if w[1] == 0 {
                return Err(error::GENERATION);
            }
            let cache = crate::l1::PROGRAM_CACHE;
            let mut programs = [(0, 0); 3];
            for (t, p) in programs.iter_mut().enumerate() {
                let (at, len) = (w[2 + 2 * t], w[3 + 2 * t]);
                if at == 0 && len == 0 {
                    continue;
                }
                // The length word may carry `mailbox::loops::LOOPED` (a loop
                // header leads the program), which the runner reads; the
                // bounds are the words'.
                let words = len & crate::dataflow::LENGTH_MASK;
                let bytes = words as u64 * 4;
                if at % 16 != 0
                    || words > crate::mailbox::PROGRAM_MAX
                    || !cache.contains(at as u64, bytes)
                {
                    return Err(error::PROGRAM);
                }
                *p = (at, len);
            }
            return Ok(if w[0] == op::LAUNCH {
                Entry::Launch {
                    generation: w[1],
                    programs,
                }
            } else {
                Entry::Kernel {
                    generation: w[1],
                    programs,
                }
            });
        }
        if w[0] == op::WAIT {
            return match w[1] {
                0 => Ok(Entry::Wait { prefetch: false }),
                WAIT_PREFETCH => Ok(Entry::Wait { prefetch: true }),
                _ => Err(error::RANGE),
            };
        }
        if w[0] == op::BARRIER {
            // Word 5, a wait's barriers ([`BARRIER_STANDS_FOR`]): zero on an arrival.
            if w[2] > 0x3f
                || w[3] > 0x3f
                || w[4] > 1
                || (w[4] == 0 && w[5] != 0)
                || w[5] > 0xffff
                || w[6] > 1
                || w[7] != 0
            {
                return Err(error::OP);
            }
            return Ok(Entry::Barrier {
                target: w[1],
                x: w[2] as u8,
                y: w[3] as u8,
                arrive: w[4] == 0,
                release: w[6] == 1,
            });
        }
        if w[0] == op::CALL {
            // Entries are 32 bytes, read 32-byte aligned; a channel's offset
            // fits the word (`crate::dram`).
            if w[3] == 0 || w[2] % ENTRY_BYTES as u32 != 0 || w[6] != 0 || w[7] != 0 {
                return Err(error::OP);
            }
            if w[1] >= crate::dram::CHANNELS as u32 || usable & (1 << w[1]) == 0 {
                return Err(error::RANGE);
            }
            return Ok(Entry::Call {
                channel: w[1],
                offset: w[2],
                count: w[3],
                generation_base: w[4],
                barrier_base: w[5],
            });
        }
        if w[0] == op::POKE {
            if !is_role_mailbox_word(w[1]) || w[3..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Poke {
                address: w[1],
                value: w[2],
            });
        }
        if w[0] == op::SKIP_IF {
            if w[3..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            if w[1] % 4 != 0 || !crate::l1::LISTED.contains(w[1] as u64, 4) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::SkipIf {
                at: w[1],
                bound: w[2],
            });
        }
        if w[0] == op::HOST_READ || w[0] == op::HOST_WRITE {
            let host = (w[2] as u64) << 32 | w[1] as u64;
            let (l1, len) = (w[4], w[5]);
            if w[3] != 0 || w[6] != 0 || w[7] != 0 || !host_window(host) {
                return Err(error::OP);
            }
            if len == 0 {
                return Err(error::LENGTH);
            }
            let in_l1 = (l1 as u64 + len as u64) <= crate::tensix::L1_SIZE;
            let one_word = (w[1] as u64) + len as u64 <= 1 << 32;
            if host % crate::dram::ALIGN != l1 as u64 % crate::dram::ALIGN || !in_l1 || !one_word {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Host {
                write: w[0] == op::HOST_WRITE,
                host_lo: w[1],
                host_hi: w[2],
                l1,
                len,
            });
        }
        if w[0] == op::TILIZE || w[0] == op::UNTILIZE {
            let (block, stride, slot, valid) = (w[1], w[2], w[3], w[4]);
            if valid & !0x1f1f != 0 || w[5..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            let l1 = crate::tensix::L1_SIZE;
            // What it touches of the block: its valid rows' valid columns.
            let (rows, cols) = (
                fill::extent(valid & 0xff) as u64,
                fill::extent(valid >> 8) as u64,
            );
            let block_end = block as u64 + (rows - 1) * stride as u64 + 4 * cols;
            if block % 4 != 0
                || stride % 4 != 0
                || (stride as u64) < 4 * cols
                || slot % 16 != 0
                || block_end > l1
                || slot as u64 + 4096 > l1
            {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Tilize {
                tilize: w[0] == op::TILIZE,
                block,
                stride,
                slot,
                valid,
            });
        }
        if matches!(w[0], op::FILL | op::FILL_HALFWORDS) {
            if w[0] == op::FILL_HALFWORDS && w[1] > u16::MAX as u32 {
                return Err(error::OP);
            }
            let bytes = if w[0] == op::FILL_HALFWORDS {
                BF16_TILE_SLOT
            } else {
                TILE_SLOT
            };
            let slot = |at: u32| at % 16 == 0 && at as u64 + bytes <= crate::tensix::L1_SIZE;
            if !slot(w[3]) {
                return Err(error::ALIGNMENT);
            }
            // Only the region's bits, and nothing past them: a valid-row
            // count past 32 would walk past the tile.
            if w[2] & !0x1f1f != 0 || w[4..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Fill {
                value: w[1],
                param: w[2],
                dst: w[3],
                halfwords: w[0] == op::FILL_HALFWORDS,
            });
        }
        Descriptor::decode(usable, w[0], w[1], w[2], w[3], w[4], w[5]).map(|descriptor| {
            Entry::Move {
                descriptor,
                transform,
            }
        })
    }
}

pub mod error {
    pub const NONE: u32 = 0;
    /// An op that is neither read nor write.
    pub const OP: u32 = 1;
    /// A channel the chip does not report usable, or a range past its extent.
    pub const RANGE: u32 = 2;
    /// A port beyond the channel's three.
    pub const PORT: u32 = 3;
    /// DRAM and L1 addresses not congruent mod 64 (read, `dram::ALIGN`) or 16
    /// (write), or an L1 range outside L1.
    pub const ALIGNMENT: u32 = 4;
    /// Zero bytes.
    pub const LENGTH: u32 = 5;
    /// A role panicked while running an [`super::op::KERNEL`] entry.
    pub const ROLE: u32 = 6;
    /// A [`super::op::KERNEL`] entry with generation zero.
    pub const GENERATION: u32 = 7;
    /// A [`super::op::KERNEL`] entry naming a program outside the program
    /// cache, misaligned, or longer than a program may be.
    pub const PROGRAM: u32 = 8;
    /// The tile's other mover has stopped on an error or panicked, or is not
    /// idle when a packet needs it.
    pub const PEER: u32 = 9;
    /// An entry or record the mover's direction does not run: a GDDR write on
    /// RISCV B, which only reads (`Mover::permits`).
    pub const DIRECTION: u32 = 10;
    /// A native operation rejected a logical input: a division by zero, or an index outside
    /// its table (an indexed copy's or a row lookup's).
    pub const DOMAIN: u32 = 11;
    // 12 is retired, never to be reused: a host-encoded read that failed the card's checksum
    // (`ENCODED`), deleted on 2026-11-28 with the fast read mode.
    /// A tensor reference in a layout its record does not read: a weight laid by column
    /// ([`super::record::REF_BY_COLUMN`]) anywhere but a [`super::record::GATHER`], or a reader's
    /// L1 order by column ([`super::record::REF_L1_BY_COLUMN`]) on what cannot take it.
    pub const LAYOUT: u32 = 13;
    /// A wait for the mover's own multicasts' write acknowledgements (NC's run of
    /// [`super::op::WRITE_L1_MCAST`]s, B's last barrier release) cancelled through the streams'
    /// abort word before they all arrived: `super::ACK_WAIT` names what it waited for.
    pub const ACKS: u32 = 14;

    /// A code's name, for reports.
    pub const fn name(code: u32) -> &'static str {
        match code {
            NONE => "none",
            OP => "OP",
            RANGE => "RANGE",
            PORT => "PORT",
            ALIGNMENT => "ALIGNMENT",
            LENGTH => "LENGTH",
            ROLE => "ROLE",
            GENERATION => "GENERATION",
            PROGRAM => "PROGRAM",
            PEER => "PEER",
            DIRECTION => "DIRECTION",
            DOMAIN => "DOMAIN",
            LAYOUT => "LAYOUT",
            ACKS => "ACKS",
            // A credit wait cancelled by an E1 that took a record or acknowledgement out of
            // sequence (`crate::eth::mover::ABORT_TILE`): the abort word's code is the error.
            crate::eth::mover::ANOMALY_ABORT => "E1 ANOMALY_ABORT",
            _ => "unknown",
        }
    }
}

/// A descriptor, as both sides see it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Descriptor {
    pub op: u32,
    pub range: DramRange,
    pub port: u8,
    pub l1: u32,
}

impl Descriptor {
    /// Decode the raw words the mover reads, against the chip's `usable` mask.
    /// Everything the mover does starts here, so every refusal is here too.
    pub fn decode(
        usable: u32,
        op: u32,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Result<Self, u32> {
        if op != op::READ && op != op::WRITE {
            return Err(error::OP);
        }
        // (`op::LIST` is dispatched before a descriptor is decoded.)
        if len == 0 {
            return Err(error::LENGTH);
        }
        if port >= crate::dram::PORTS as u32 {
            return Err(error::PORT);
        }
        let dram = Dram::from_usable_mask(usable as u8);
        let range = u8::try_from(channel)
            .ok()
            .and_then(|c| dram.channel(c))
            .and_then(|c| c.range(offset as u64, len as u64))
            .ok_or(error::RANGE)?;
        let modulus = if op == op::READ {
            crate::dram::ALIGN
        } else {
            16
        };
        let l1_end = l1 as u64 + len as u64;
        if (offset as u64) % modulus != (l1 as u64) % modulus || l1_end > crate::tensix::L1_SIZE {
            return Err(error::ALIGNMENT);
        }
        Ok(Descriptor {
            op,
            range,
            port: port as u8,
            l1,
        })
    }
}

/// RISCV B's plain GDDR reads of one request each, made into that request in one step from
/// what a list's reads share: the chip's channels, this tile, and the transaction ID. The checks
/// are [`Descriptor::decode`]'s and [`crate::noc::niu::DramMove::new`]'s for a read on NoC #0,
/// with the port B's NoC owns ([`crate::dram::DramChannel::port_for`]); the request is that
/// move's only one, word for word, and a refusal is the code the mover gives the same entry
/// (`DramMove`'s refusals are [`error::ALIGNMENT`] there). What it does not make (not a `READ`,
/// no bytes, or more than one request) it leaves to that path.
///
/// A matmul block's gather issues one such read a tile; through the path that decodes each into
/// a [`Descriptor`] and a `DramMove` first it cost ~386 cycles a 2,112-byte tile on card 0,
/// against ~99 for a host-encoded read in a tight loop (`silicon_bench_memory::mover_gather_rate`,
/// roadmap W2: a multicast sender's strip).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ReadPlan {
    usable: u8,
    me_hi: u32,
    tag: u32,
}

impl ReadPlan {
    /// The plan for reads issued by the tile at `me` under `txn`, on a chip whose usable channels
    /// are `usable`'s bits.
    pub const fn new(usable: u32, me: (u8, u8), txn: crate::noc::niu::TxnId) -> Self {
        ReadPlan {
            usable: usable as u8,
            me_hi: crate::noc::niu::Endpoint {
                x: me.0,
                y: me.1,
                addr: 0,
            }
            .hi(),
            tag: (txn.index() as u32) << 10,
        }
    }

    /// `e`'s request, or `None` for an entry this does not make (the general path makes it, or
    /// refuses it), or the code the mover refuses `e` with.
    #[inline(always)]
    pub fn request(&self, e: &[u32; 8]) -> Result<Option<crate::noc::niu::DramRequest>, u32> {
        let [what, channel, port, offset, l1, len, ..] = *e;
        if what != op::READ {
            return Ok(None);
        }
        self.read(channel, port, offset, l1, len)
    }

    /// [`ReadPlan::request`] of `[op::READ, channel, port, offset, l1, len, 0, 0]`, from its words
    /// (`record::Sink::read`).
    #[inline(always)]
    pub fn read(
        &self,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Result<Option<crate::noc::niu::DramRequest>, u32> {
        use crate::noc::niu::{self, Niu};
        if len == 0 || len > niu::MAX_REQUEST_BYTES {
            return Ok(None);
        }
        // `Descriptor::decode`'s checks, in its order.
        if port >= crate::dram::PORTS as u32 {
            return Err(error::PORT);
        }
        let channel = match u8::try_from(channel)
            .ok()
            .and_then(|c| Dram::from_usable_mask(self.usable).channel(c))
        {
            Some(c) if offset as u64 + len as u64 <= crate::dram::CHANNEL_BYTES => c,
            _ => return Err(error::RANGE),
        };
        if (offset ^ l1) as u64 % crate::dram::ALIGN != 0
            || l1 as u64 + len as u64 > crate::tensix::L1_SIZE
        {
            return Err(error::ALIGNMENT);
        }
        // `DramMove::new`'s, on the port B's NoC owns: the endpoint always exists, and both
        // ends lie below `MMIO_START` (a channel's bytes and L1 both do).
        let at = match channel.endpoint(Niu::Noc0, channel.port_for(Niu::Noc0, port as u8)) {
            Some(at) => at,
            None => return Err(error::ALIGNMENT),
        };
        Ok(Some(niu::DramRequest {
            targ: offset,
            targ_hi: niu::Endpoint {
                x: at.x(),
                y: at.y(),
                addr: 0,
            }
            .hi(),
            ret: l1,
            ret_hi: self.me_hi,
            tag: self.tag,
            ctrl: niu::CMD_RD | niu::RESP_MARKED | niu::STATIC_VC_1,
            len,
        }))
    }

    /// The endpoint words of every channel and port this plan reads through ([`ReadTable`],
    /// its chip's alone): made once, then each read is [`ReadPlan::read_from`].
    pub fn table(&self) -> ReadTable {
        ReadTable::new(self.usable as u32)
    }

    /// [`ReadPlan::read`], word for word and refusal for refusal, its endpoint looked up in
    /// `table`, which is this plan's chip's ([`ReadPlan::table`]; any tile's, any ID's: a table
    /// holds only the chip's endpoints).
    #[inline(always)]
    pub fn read_from(
        &self,
        table: &ReadTable,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Result<Option<crate::noc::niu::DramRequest>, u32> {
        use crate::noc::niu;
        if len == 0 || len > niu::MAX_REQUEST_BYTES {
            return Ok(None);
        }
        if port >= crate::dram::PORTS as u32 {
            return Err(error::PORT);
        }
        let hi = match table.hi.get(channel as usize) {
            Some(ports) if offset as u64 + len as u64 <= crate::dram::CHANNEL_BYTES => {
                ports[port as usize]
            }
            _ => return Err(error::RANGE),
        };
        if hi == 0 {
            return Err(error::RANGE);
        }
        if (offset ^ l1) as u64 % crate::dram::ALIGN != 0
            || l1 as u64 + len as u64 > crate::tensix::L1_SIZE
        {
            return Err(error::ALIGNMENT);
        }
        Ok(Some(niu::DramRequest {
            targ: offset,
            targ_hi: hi,
            ret: l1,
            ret_hi: self.me_hi,
            tag: self.tag,
            ctrl: niu::CMD_RD | niu::RESP_MARKED | niu::STATIC_VC_1,
            len,
        }))
    }

    /// [`ReadPlan::read`]'s request without its range and alignment checks: a timing probe's
    /// ([`PROBE_GATHER`]), for a record the host made. The endpoint is still the one B's NoC
    /// owns (`DramChannel::port_for`, SYS-1419: a read through the other NoC's endpoint can
    /// hang); a channel the chip lacks gives `None`.
    #[inline(always)]
    pub fn read_unchecked(
        &self,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Option<crate::noc::niu::DramRequest> {
        use crate::noc::niu::{self, Niu};
        let c = Dram::from_usable_mask(self.usable).channel(channel as u8)?;
        let at = c.endpoint(Niu::Noc0, c.port_for(Niu::Noc0, port as u8))?;
        Some(niu::DramRequest {
            targ: offset,
            targ_hi: niu::Endpoint {
                x: at.x(),
                y: at.y(),
                addr: 0,
            }
            .hi(),
            ret: l1,
            ret_hi: self.me_hi,
            tag: self.tag,
            ctrl: niu::CMD_RD | niu::RESP_MARKED | niu::STATIC_VC_1,
            len,
        })
    }
}

/// A chip's read endpoints, looked up once ([`ReadTable::new`], [`ReadPlan::table`]):
/// `hi[channel][port]` the request's target word through the port B's NoC owns, 0 for a channel
/// the chip lacks. It depends on the chip's usable channels alone, so RISCV B makes one at start
/// and keeps it in local data RAM, and every record's reads look their endpoints up in it in
/// place ([`ReadPlan::read_from`]). All zeros is the table of a chip with no channels, which
/// refuses every read.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReadTable {
    hi: [[u32; crate::dram::PORTS as usize]; crate::dram::CHANNELS as usize],
    usable: u32,
}

impl ReadTable {
    /// The table of a chip with no usable channels: every read refused.
    pub const EMPTY: ReadTable = ReadTable {
        hi: [[0; crate::dram::PORTS as usize]; crate::dram::CHANNELS as usize],
        usable: 0,
    };

    /// The endpoints of a chip whose usable channels are `usable`'s bits.
    pub fn new(usable: u32) -> ReadTable {
        use crate::noc::niu::{self, Niu};
        let mut hi = [[0u32; crate::dram::PORTS as usize]; crate::dram::CHANNELS as usize];
        let dram = Dram::from_usable_mask(usable as u8);
        for (c, ports) in hi.iter_mut().enumerate() {
            let Some(channel) = dram.channel(c as u8) else {
                continue;
            };
            for (port, word) in ports.iter_mut().enumerate() {
                if let Some(at) =
                    channel.endpoint(Niu::Noc0, channel.port_for(Niu::Noc0, port as u8))
                {
                    // Never zero: an endpoint's coordinates are not both zero.
                    *word = niu::Endpoint {
                        x: at.x(),
                        y: at.y(),
                        addr: 0,
                    }
                    .hi();
                }
            }
        }
        ReadTable { hi, usable }
    }

    /// The usable channels this table was made for.
    #[inline(always)]
    pub fn usable(&self) -> u32 {
        self.usable
    }
}

/// What B stamps, in `trace_mode::OPS`, as an entry headed by `CALL` with argument 3 around the
/// wait a split barrier ([`SPLIT_BARRIERS`]) deferred into the next op: from the first entry that
/// cannot run under the barrier (or a pair's end, or a trace chunk's fetch on the coordinator) to
/// the release. The same family as [`trace_mode::FETCH`]: no entry is headed by `CALL`. Its time
/// is the barrier's, which arrived in the op before. (At the file's end, so no line of the
/// firmware's panic locations moves.)
pub const SPLIT_WAIT: u32 = op::CALL | 3 << 8;

/// [`TRACE_WINDOW`]'s flag (a `profile` image's): the window's first op, `lo`, stamps its barrier
/// alone (and B's deferred wait for it, [`SPLIT_WAIT`]). The op before the first one timed only
/// bounds it, so an op too big to share a window with the next is no longer stamped whole as its
/// lead. With the flags, `lo` and `hi` are [`TRACE_WINDOW_OPS`] wide.
pub const TRACE_WINDOW_LEAD_BARE: u32 = 1 << 15;

/// [`TRACE_WINDOW`]'s flag (a `profile` image's): every op of the window stamps its barriers
/// alone. An op whose entries alone would outrun the stamp buffer is timed whole that way, from
/// the barrier before it to its own.
pub const TRACE_WINDOW_BARE: u32 = 1 << 31;

/// The ops [`TRACE_WINDOW`]'s `lo` and `hi` can name beside its flags.
pub const TRACE_WINDOW_OPS: u32 = 1 << 15;

/// A window word's `(lo, hi, flags)` ([`TRACE_WINDOW`], [`TRACE_WINDOW_LEAD_BARE`],
/// [`TRACE_WINDOW_BARE`]).
#[inline]
pub const fn trace_window(word: u32) -> (u32, u32, u32) {
    let mask = TRACE_WINDOW_OPS - 1;
    (
        word & mask,
        (word >> 16) & mask,
        word & (TRACE_WINDOW_LEAD_BARE | TRACE_WINDOW_BARE),
    )
}

/// RISCV NC's counter samples, in a `profile` image: for each pair whose writer section B armed
/// NC's entry log for ([`trace_mode::NC_LOG`], within B's stamping window), NC reads the tile's
/// wall clock and the counters a table names ([`crate::perf`]) as it takes the pair (`BEGIN`) and
/// once the section's writes have landed, before it reports the pair done (`END`), and logs both
/// in its entry log ([`nc_log`]): a record of kind `BEGIN` or `END` whose argument is the reads'
/// count `n`, then the clock's low word, then the `n` values in the table's order.
///
/// The host writes the table at [`TABLE`] and then a new [`GENERATION`] (0 is off). NC takes up a
/// new generation at the next pair it samples: it checks every access with [`check`] (the
/// [`crate::perf`] allow-lists) before touching any, makes the table's writes once, in order (what
/// arms or stops the banks), and writes [`LOADED`] and [`REFUSED`]. Nothing is sampled under a
/// refused table. The banks then count on: a sample only reads (they can be read while they
/// count), so an op's counts are the differences of its two samples.
pub mod nc_counters {
    /// The table, above what NC's mover uses.
    pub const TABLE: u64 = super::nc::END;
    /// The most reads a sample makes.
    pub const MAX_READS: u32 = 8;
    /// The most writes a table makes when it is taken up.
    pub const MAX_WRITES: u32 = 16;
    /// The host's: the table's generation, 0 for none.
    pub const GENERATION: u64 = TABLE;
    /// The host's: the reads' count, and the writes' in bits 8 and up ([`counts`]).
    pub const COUNTS: u64 = TABLE + 4;
    /// The host's: [`MAX_READS`] addresses.
    pub const READS: u64 = TABLE + 8;
    /// The host's: [`MAX_WRITES`] pairs of an address and a value.
    pub const WRITES: u64 = READS + 4 * MAX_READS as u64;
    /// NC's: the generation it took up last.
    pub const LOADED: u64 = WRITES + 8 * MAX_WRITES as u64;
    /// NC's: what [`check`] said of [`LOADED`]'s table, 0 if nothing was refused.
    pub const REFUSED: u64 = LOADED + 4;
    /// The table's end.
    pub const END: u64 = REFUSED + 4;
    const _: () = assert!(END <= crate::mailbox::MAILBOX_REGION_END);

    /// The kind of the record NC logs as it takes a pair ([`super::nc_log::tag`]).
    pub const BEGIN: u32 = 8;
    /// The kind of the record NC logs once a pair's writes have landed.
    pub const END_KIND: u32 = 9;
    /// The host's stamp event (`crate::mailbox::trace`, from `MOVER`) for half of a sample's
    /// value: bit 16 of its detail says which half, its low 16 bits hold it.
    pub const VALUE_EVENT: u32 = 35;
    /// [`REFUSED`] for counts out of range.
    pub const BAD_COUNTS: u32 = u32::MAX;

    /// The [`COUNTS`] word.
    #[inline]
    pub const fn counts(reads: u32, writes: u32) -> u32 {
        reads | writes << 8
    }

    /// Whether a log record of `tag` is a sample ([`BEGIN`] or [`END_KIND`]), and how many values
    /// follow its clock word.
    #[inline]
    pub const fn sample(tag: u32) -> Option<u32> {
        match super::nc_log::kind(tag) {
            BEGIN | END_KIND => Some(super::nc_log::arg(tag)),
            _ => None,
        }
    }

    /// Registers of a block as a core looks them up, a bit a word: the spans `from..=to` of byte
    /// offsets from the block's base.
    const fn bits<const N: usize>(spans: &[(u32, u32)]) -> [u32; N] {
        let mut table = [0; N];
        let mut i = 0;
        while i < spans.len() {
            let mut d = spans[i].0;
            while d <= spans[i].1 {
                table[d as usize / 128] |= 1 << (d / 4 % 32);
                d += 4;
            }
            i += 1;
        }
        table
    }

    /// Whether `table` ([`bits`]) lists the byte offset `d`. Once in a mover's image, which has no
    /// room for each list's compares.
    #[inline(never)]
    const fn listed(table: &[u32], d: u32) -> bool {
        d % 4 == 0
            && (d / 128) < table.len() as u32
            && table[(d / 128) as usize] >> (d / 4 % 32) & 1 == 1
    }

    /// What [`writable`] lists of the debug registers: each bank's period, mode and control
    /// (Threads', Unpack's and Math's lie together, then L1's, then Pack's) and
    /// [`crate::perf::L1_MUX`].
    const WRITABLE: [u32; 5] = bits(&[(0, 0x20), (0x30, 0x38), (0xF0, 0xF8), (0x218, 0x218)]);

    /// What [`readable`] lists of the debug registers: what is [`WRITABLE`], each bank's cycles and
    /// count (all five together), [`crate::perf::FEATURE_DISABLE`] and the wall clock.
    const READABLE: [u32; 5] = bits(&[
        (0, 0x20),
        (0x30, 0x38),
        (0x68, 0x68),
        (0xF0, 0xF8),
        (0x100, 0x124),
        (0x1F0, 0x1F0),
        (0x1F8, 0x1F8),
        (0x218, 0x218),
    ]);

    /// The NoC counters [`crate::perf::niu::named`] names, a word an index.
    const NAMED: [u32; 2] = bits(&[
        (4, 3 * 4),
        (5 * 4, 5 * 4),
        (8 * 4, 8 * 4),
        (16 * 4, 31 * 4),
        (50 * 4, 51 * 4),
    ]);

    /// Whether a table may name `a` among its writes (`write`) or its reads.
    #[inline]
    pub const fn allowed(a: u32, write: bool) -> bool {
        // The second interface's registers are 0x1_0000 above the first's.
        let n = a.wrapping_sub(crate::perf::niu::counter(0, 0) as u32) & !0x1_0000;
        let table = if write { &WRITABLE } else { &READABLE };
        listed(table, a.wrapping_sub(crate::tensix::DEBUG_REGS_BASE as u32))
            || (!write && listed(&NAMED, n))
    }

    /// [`crate::perf::may_write`] as a core checks it.
    #[inline]
    pub const fn writable(a: u32) -> bool {
        allowed(a, true)
    }

    /// [`crate::perf::may_read`] as a core checks it: the debug registers of [`READABLE`] and the NoC
    /// counters named on both interfaces.
    #[inline]
    pub const fn readable(a: u32) -> bool {
        allowed(a, false)
    }

    /// A table's check, the same in NC and on the host: 0 if every read is [`readable`] and every
    /// write [`writable`], else [`BAD_COUNTS`] or 1 + the index of the first refused (the reads
    /// first, then the writes).
    #[inline]
    pub fn check(counts: u32, reads: &[u32], writes: &[[u32; 2]]) -> u32 {
        let (n, m) = (counts & 0xff, counts >> 8);
        if n == 0 || n > MAX_READS || m > MAX_WRITES {
            return BAD_COUNTS;
        }
        for (i, &r) in reads[..n as usize].iter().enumerate() {
            if !readable(r) {
                return 1 + i as u32;
            }
        }
        for (j, w) in writes[..m as usize].iter().enumerate() {
            if !writable(w[0]) {
                return 1 + n + j as u32;
            }
        }
        0
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// What a core checks is exactly what the allow-lists allow, over the whole debug block and
        /// both NoC interfaces' registers, word by word.
        #[test]
        fn the_lists_are_the_allow_lists() {
            use crate::perf::{may_read, may_write};
            let spans = [
                0xFFB1_2000..0xFFB1_3000u64,
                0xFFB2_0000..0xFFB2_1000,
                0xFFB3_0000..0xFFB3_1000,
            ];
            for span in spans {
                for a in span.step_by(4) {
                    let w = a as u32;
                    assert_eq!(readable(w), may_read(a), "{a:#x}");
                    assert_eq!(writable(w), may_write(a), "{a:#x}");
                }
            }
            // Nowhere else either: every word of the four gigabytes the core could name.
            let mut allowed = 0u32;
            for w in (0..=u32::MAX).step_by(4) {
                if readable(w) {
                    allowed += 1;
                    assert!(may_read(w.into()), "{w:#x}");
                }
                assert!(!writable(w) || may_write(w.into()), "{w:#x}");
            }
            assert_eq!(allowed, 75);
        }

        #[test]
        fn a_table_is_checked_access_by_access() {
            use crate::perf::{niu, Bank};
            let clock = crate::tensix::timestamper::WALL_CLOCK_L as u32;
            let acks = niu::counter(1, niu::WRITE_ACKS) as u32;
            let r = Bank::Math.regs();
            let arm = [[r.period as u32, 0], [r.control as u32, 1]];
            let reads = [clock, acks];
            assert_eq!(check(counts(2, 2), &reads, &arm), 0);
            // Any address off the lists, read or written, is named by its place.
            let reset = crate::tensix::SOFT_RESET_0 as u32;
            assert_eq!(check(counts(2, 0), &[clock, reset], &[]), 2);
            assert_eq!(check(counts(2, 2), &reads, &[arm[0], [reset, 0]]), 4);
            // A count register may be read, never written.
            assert_eq!(check(counts(1, 1), &[clock], &[[r.count as u32, 0]]), 2);
            for bad in [counts(0, 0), counts(9, 0), counts(1, 17)] {
                assert_eq!(check(bad, &[clock; 9], &[[0; 2]; 17]), BAD_COUNTS);
            }
            assert_eq!(sample(super::super::nc_log::tag(BEGIN, 3)), Some(3));
            assert_eq!(sample(super::super::nc_log::tag(END_KIND, 8)), Some(8));
            assert_eq!(
                sample(super::super::nc_log::tag(super::super::nc_log::WRITE, 0)),
                None
            );
        }
    }
}

#[cfg(test)]
mod tests {

    /// An entry's own time goes to one entry sum by what it is, and an entry whose time the `OPS`
    /// mode stamps, or that stamps waits inside it, to none: a row never holds a stamped span twice.
    #[test]
    fn an_entry_is_timed_in_one_sum_or_none() {
        use super::b_totals::{of_entry, What, CYCLES, ENTRIES};
        use super::{op, record, trace_mode};
        for o in 0..0x100 {
            match of_entry(o) {
                Some(w) => {
                    assert!((ENTRIES..CYCLES).contains(&(w as usize)), "{o:#x}");
                    assert!(!trace_mode::ops_stamped(o), "{o:#x}");
                }
                None => assert!(
                    trace_mode::ops_stamped(o)
                        || matches!(o, op::PAIR_CALL | op::PAIR | op::WAIT | op::CALL),
                    "{o:#x}"
                ),
            }
        }
        assert_eq!(of_entry(record::GATHER), Some(What::Gather));
        assert_eq!(of_entry(record::SELECT_ROWS), Some(What::Select));
        assert_eq!(of_entry(record::GATHER_INDEXED), Some(What::Indexed));
        assert_eq!(of_entry(record::READ_RUN), Some(What::Records));
        assert_eq!(of_entry(record::POKE_RUN), None);
        assert_eq!(of_entry(op::READ), Some(What::Reads));
        assert_eq!(of_entry(op::READ_TRANSPOSED), Some(What::Reads));
        assert_eq!(of_entry(op::READ_L1), Some(What::L1));
        assert_eq!(of_entry(op::FILL), Some(What::Copies));
        assert_eq!(of_entry(op::CREDIT), Some(What::Singles));
        assert_eq!(of_entry(op::BARRIER), None);
        assert_eq!(of_entry(op::KERNEL), None);
    }

    /// A list's plain `READ` on RISCV B (`read_one` in the mover) is its plan's request read from the
    /// chip's table, and goes to the general path only where that gives none. This holds it to the
    /// general path, `Entry::decode` and then the move, for every form a plain read can take: every
    /// length up to 130 bytes and every last partial tile, both sides of one request's limit, odd but
    /// congruent addresses, both ends of a channel and of L1, channels and ports out of range, chips
    /// with channels missing, and the two words a read leaves unused not zero. One request where the
    /// plan makes one; the same refusal where it refuses; `None` only for no bytes or more than one
    /// request, which the mover gives the general path whole.
    #[test]
    fn a_plain_read_entry_is_what_the_general_path_makes() {
        extern crate std;
        use super::*;
        use crate::noc::niu::{self, DramMove, Niu, TxnId};
        use std::{format, vec::Vec};
        let txn = TxnId::new(TXN_B).unwrap();
        let me = (3u8, 4u8);
        let general = |usable: u32, w: [u32; 8]| -> Result<Vec<niu::DramRequest>, u32> {
            let Entry::Move { descriptor: d, .. } = Entry::decode(usable, w)? else {
                panic!("a READ decodes to a move: {w:x?}");
            };
            let port = d.range.channel().port_for(Niu::Noc0, d.port);
            let mv = DramMove::new(d.range, port, d.l1, false, me, txn, Niu::Noc0)
                .map_err(|_| error::ALIGNMENT)?;
            Ok(mv.words().collect())
        };
        let end = crate::dram::CHANNEL_BYTES as u32;
        let l1_end = crate::tensix::L1_SIZE as u32;
        let mut lens: Vec<u32> = (0..=130).collect();
        for tile in [2112u32, 4160, 16384] {
            lens.extend((1..64).map(|short| tile - short));
        }
        lens.extend([2112, 4160, 16384, 16385, 16448, 40_000, u32::MAX]);
        let places = |len: u32| {
            [
                (0x4000, 0x2_0000),
                (0x4041, 0x2_0001),
                (0x4040, 0x2_0000),
                (0x4000, 0x2_0010),
                (end.wrapping_sub(len), 0x2_0000 + end.wrapping_sub(len) % 64),
                (
                    end.wrapping_sub(len) + 64,
                    0x2_0000 + end.wrapping_sub(len) % 64,
                ),
                (
                    0x4000 + l1_end.wrapping_sub(len) % 64,
                    l1_end.wrapping_sub(len),
                ),
                (0x4000, (l1_end.wrapping_sub(len) + 64) & !63),
                (u32::MAX - 63, 0x2_0000 + 1),
            ]
        };
        let mut seen = [0usize; 4];
        for usable in [0xFFu32, 0b1011_0110] {
            let plan = ReadPlan::new(usable, me, txn);
            let table = plan.table();
            for len in lens.iter().copied() {
                for (offset, l1) in places(len) {
                    for channel in [0u32, 1, 3, 7, 8, 255, 256, u32::MAX] {
                        for port in [0u32, 2, 3, 4, u32::MAX] {
                            for spare in [[0u32, 0], [1, u32::MAX]] {
                                let w =
                                    [op::READ, channel, port, offset, l1, len, spare[0], spare[1]];
                                let want = general(usable, w);
                                let got = plan.read_from(&table, channel, port, offset, l1, len);
                                let case = format!("{w:x?} on {usable:#x}");
                                match (got, &want) {
                                    (Ok(Some(r)), Ok(requests)) => {
                                        assert_eq!(requests.as_slice(), [r], "{case}");
                                        seen[0] += 1;
                                    }
                                    (Err(code), Err(refused)) => {
                                        assert_eq!(code, *refused, "{case}");
                                        seen[1] += 1;
                                    }
                                    (Ok(None), Ok(requests)) => {
                                        assert!(requests.len() > 1, "{case}: {requests:x?}");
                                        seen[2] += 1;
                                    }
                                    // The mover hands it to the general path, whose refusal it gives.
                                    (Ok(None), Err(refused)) => {
                                        assert!(len == 0 || len > niu::MAX_REQUEST_BYTES, "{case}");
                                        if len == 0 {
                                            assert_eq!(*refused, error::LENGTH, "{case}");
                                        }
                                        seen[3] += 1;
                                    }
                                    (got, want) => panic!("{case}: {got:x?} against {want:x?}"),
                                }
                            }
                        }
                    }
                }
            }
        }
        // Every outcome, many times.
        assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    }

    /// A [`ReadTable`]'s read is its plan's ([`ReadPlan::read`]), request for request and refusal
    /// for refusal, over every channel and port and at every edge of the plan's checks, on chips
    /// with channels missing.
    #[test]
    fn a_read_table_reads_as_its_plan_does() {
        use super::*;
        let txn = crate::noc::niu::TxnId::new(TXN_B).unwrap();
        let end = crate::dram::CHANNEL_BYTES as u32;
        let l1_end = crate::tensix::L1_SIZE as u32;
        for usable in [0xFFu32, 0b1011_0110, 0b0000_0001] {
            let plan = ReadPlan::new(usable, (3, 4), txn);
            let table = plan.table();
            assert_eq!(table, ReadTable::new(usable));
            assert_eq!(table.usable(), usable);
            for channel in 0..10u32 {
                for port in 0..4u32 {
                    for (offset, l1, len) in [
                        (0x4000, 0x2_0000, 2112),
                        (0x4000, 0x2_0000, 0),
                        (0x4000, 0x2_0000, 16384),
                        (0x4000, 0x2_0000, 16385),
                        (end - 2112, 0x2_0000, 2112),
                        (end - 2111, 0x2_0000, 2112),
                        (0x4010, 0x2_0000, 2112),
                        (0x4000, l1_end - 2112, 2112),
                        (0x4000, l1_end - 2111 + 63, 2112),
                        (u32::MAX - 64, 0x2_0000, 2112),
                    ] {
                        assert_eq!(
                            plan.read_from(&table, channel, port, offset, l1, len),
                            plan.read(channel, port, offset, l1, len),
                            "{usable:#x} channel {channel} port {port} {offset:#x} {l1:#x} {len}"
                        );
                    }
                }
            }
        }
    }

    /// One table serves every tile and every read ID on its chip (RISCV B keeps one): a plan of
    /// another tile or ID reads from it as that plan reads alone; a table of another chip's
    /// channels does not; and the empty table, a chip with no channels, refuses every read.
    #[test]
    fn one_read_table_serves_every_tile_and_id_of_its_chip() {
        use super::*;
        use crate::noc::niu::TxnId;
        for usable in [0xFFu32, 0b1011_0110] {
            let table = ReadTable::new(usable);
            for (me, id) in [
                ((3, 4), TXN_B),
                ((1, 2), TXN_B),
                ((7, 9), TXN_B + 1),
                ((1, 2), 0),
            ] {
                let plan = ReadPlan::new(usable, me, TxnId::new(id).unwrap());
                for channel in 0..8u32 {
                    for port in 0..3u32 {
                        assert_eq!(
                            plan.read_from(&table, channel, port, 0x4000, 0x2_0000, 2112),
                            plan.read(channel, port, 0x4000, 0x2_0000, 2112),
                            "{usable:#x} {me:?} id {id} channel {channel} port {port}"
                        );
                    }
                }
            }
        }
        let plan = ReadPlan::new(0xFF, (3, 4), TxnId::new(TXN_B).unwrap());
        assert_eq!(
            plan.read_from(&ReadTable::new(0b0000_0001), 5, 0, 0x4000, 0x2_0000, 2112),
            Err(error::RANGE),
            "a channel the table's chip lacks"
        );
        assert_eq!(ReadTable::EMPTY, ReadTable::new(0));
        for channel in 0..8u32 {
            assert_eq!(
                plan.read_from(&ReadTable::EMPTY, channel, 0, 0x4000, 0x2_0000, 2112),
                Err(error::RANGE)
            );
        }
    }

    /// [`ReadPlan::request`] is the mover's general path for every read of one request: an entry
    /// decoded ([`Descriptor::decode`]), its port the one B's NoC owns, its move made
    /// ([`crate::noc::niu::DramMove::new`], a refusal [`error::ALIGNMENT`]) and that move's one
    /// request -- word for word, refusal for refusal, over entries at and past every edge the
    /// checks draw (channels the chip lacks, ports, a channel's end, L1's end, congruence,
    /// request size) on chips with channels missing.
    /// The gather probe's unchecked request ([`ReadPlan::read_unchecked`]) is the checked one
    /// wherever the checks pass, the port B's NoC owns included (SYS-1419), on chips with
    /// channels missing; a channel the chip lacks makes none.
    #[test]
    fn an_unchecked_read_is_the_checked_one_where_the_checks_pass() {
        use super::*;
        let txn = crate::noc::niu::TxnId::new(TXN_B).unwrap();
        for usable in [0xFFu32, 0b1011_0110] {
            let plan = ReadPlan::new(usable, (1, 2), txn);
            for channel in 0..8u32 {
                for port in 0..3u32 {
                    let checked = plan.read(channel, port, 0x4000, 0x2_0000, 2112);
                    let unchecked = plan.read_unchecked(channel, port, 0x4000, 0x2_0000, 2112);
                    match checked {
                        Ok(Some(r)) => {
                            assert_eq!(unchecked, Some(r), "{usable:#x} {channel} {port}")
                        }
                        _ => assert_eq!(unchecked, None, "{usable:#x} {channel} {port}"),
                    }
                }
            }
        }
        assert_eq!(probe_gather::modes(probe_gather::MAGIC | 3), 3);
        assert_eq!(
            probe_gather::modes(0x1234_0003),
            0,
            "a stale word means nothing"
        );
    }

    #[test]
    fn a_read_plan_makes_what_the_general_path_makes() {
        use super::*;
        use crate::noc::niu::{self, DramMove, Niu, TxnId};
        let reference = |usable: u32, me: (u8, u8), txn: TxnId, e: [u32; 8]| {
            if e[0] != op::READ || e[5] == 0 || e[5] > niu::MAX_REQUEST_BYTES {
                return Ok(None);
            }
            let d = Descriptor::decode(usable, e[0], e[1], e[2], e[3], e[4], e[5])?;
            let port = d.range.channel().port_for(Niu::Noc0, d.port);
            let mv = DramMove::new(d.range, port, d.l1, false, me, txn, Niu::Noc0)
                .map_err(|_| error::ALIGNMENT)?;
            let mut words = mv.words();
            let r = words
                .next()
                .expect("a move of at least one byte has a request");
            assert!(words.next().is_none(), "one request");
            Ok(Some(r))
        };
        let top = crate::dram::CHANNEL_BYTES as u32;
        let l1_top = crate::tensix::L1_SIZE as u32;
        let lens = [0u32, 1, 64, 2112, 4160, 16384, 16385];
        let offsets = |len: u32| {
            [
                0,
                64,
                65,
                64 << 20,
                top.wrapping_sub(len),
                top.wrapping_sub(len) + 64,
                top,
                u32::MAX - 63,
            ]
        };
        let l1s = |len: u32| {
            [
                0u32,
                0x2_0000,
                0x2_0001,
                l1_top - len,
                l1_top - len + 64,
                l1_top,
            ]
        };
        let mut seen = [0usize; 3];
        for usable in [0xFFu32, 0x0F, 0xF1, 0] {
            for (me, txn) in [((1u8, 2u8), TXN_B), ((16, 11), TXN_PREFETCH)] {
                let txn = TxnId::new(txn).unwrap();
                let plan = ReadPlan::new(usable, me, txn);
                for what in [op::READ, op::WRITE, op::READ_TRANSPOSED] {
                    for channel in [0u32, 3, 4, 7, 8, 255, 256] {
                        for port in 0..5u32 {
                            for len in lens {
                                for offset in offsets(len) {
                                    for l1 in l1s(len) {
                                        let e = [what, channel, port, offset, l1, len, 0, 0];
                                        let want = reference(usable, me, txn, e);
                                        assert_eq!(plan.request(&e), want, "{e:x?} on {usable:#x}");
                                        seen[match want {
                                            Ok(Some(_)) => 0,
                                            Ok(None) => 1,
                                            Err(_) => 2,
                                        }] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Every outcome taken, many times.
        assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    }

    /// A stream's cap from [`STREAM_CAP`]'s word: the low half for FP32, the high half for BF16
    /// unless it is 0, and 0 the tile cap; an older host's plain word is both.
    #[test]
    fn a_stream_cap_word_holds_an_fp32_cap_and_a_bf16_one() {
        let w = stream_caps(2, 3);
        assert_eq!((stream_cap(w, false), stream_cap(w, true)), (2, 3));
        assert_eq!((stream_cap(2, false), stream_cap(2, true)), (2, 2));
        let w = stream_caps(0, 4);
        assert_eq!(
            (stream_cap(w, false), stream_cap(w, true)),
            (TILE_IN_FLIGHT_CAP, 4)
        );
        assert_eq!(stream_cap(0, true), TILE_IN_FLIGHT_CAP);
    }
    /// `WRITE_L1`: a Tensix coordinate, both ranges in `DATA` and congruent mod 16, at most one
    /// request, the reserved words zero; and only NC runs it.
    #[test]
    fn an_l1_write_decodes_only_whole_and_only_on_nc() {
        use super::*;
        let to = crate::l1::LISTED.end as u32 - 4096;
        let good = [op::WRITE_L1, 4, 4, to, 0x4_0010, 4096, 0, 0];
        assert_eq!(
            Entry::decode(0xFF, [op::WRITE_L1, 4, 4, to + 16, 0x4_0010, 64, 0, 0]),
            Ok(Entry::L1Write {
                x: 4,
                y: 4,
                to: to + 16,
                from: 0x4_0010,
                len: 64
            })
        );
        let with = |k: usize, v: u32| {
            let mut e = good;
            e[k] = v;
            Entry::decode(0xFF, e)
        };
        assert!(matches!(
            Entry::decode(0xFF, good),
            Ok(Entry::L1Write { .. })
        ));
        assert_eq!(with(1, 8), Err(error::RANGE), "the non-memory column");
        assert_eq!(with(1, 9), Err(error::RANGE), "a DRAM column");
        assert_eq!(with(2, 1), Err(error::RANGE), "above the Tensix rows");
        assert_eq!(with(1, 64), Err(error::RANGE), "past six bits");
        assert_eq!(with(5, 0), Err(error::LENGTH));
        assert_eq!(with(5, 16384 + 16), Err(error::LENGTH));
        assert_eq!(with(6, 1), Err(error::LENGTH), "a reserved word");
        assert_eq!(
            with(3, to + 8),
            Err(error::ALIGNMENT),
            "not congruent mod 16"
        );
        assert_eq!(with(3, 0x1_0000), Err(error::ALIGNMENT), "below DATA");
        assert_eq!(
            with(3, crate::l1::LISTED.end as u32 - 64),
            Err(error::ALIGNMENT),
            "past what a list may name"
        );
        assert!(Mover::NC.permits(op::WRITE_L1));
        assert!(!Mover::B.permits(op::WRITE_L1));
    }

    /// `READ_L1`: the remote address third and the local fourth, otherwise `WRITE_L1`'s checks;
    /// any Tensix tile, not only the reader's own; and only B runs it.
    #[test]
    fn an_l1_read_decodes_only_whole_and_only_on_b() {
        use super::*;
        let from = crate::l1::LISTED.end as u32 - 4096;
        let good = [op::READ_L1, 5, 4, from, 0x4_0010, 4096, 0, 0];
        assert_eq!(
            Entry::decode(0xFF, [op::READ_L1, 5, 4, from + 16, 0x4_0010, 64, 0, 0]),
            Ok(Entry::L1Read {
                x: 5,
                y: 4,
                from: from + 16,
                to: 0x4_0010,
                len: 64
            })
        );
        let with = |k: usize, v: u32| {
            let mut e = good;
            e[k] = v;
            Entry::decode(0xFF, e)
        };
        assert!(matches!(
            Entry::decode(0xFF, good),
            Ok(Entry::L1Read { .. })
        ));
        assert_eq!(with(1, 8), Err(error::RANGE), "the non-memory column");
        assert_eq!(with(1, 9), Err(error::RANGE), "a DRAM column");
        assert_eq!(with(2, 1), Err(error::RANGE), "above the Tensix rows");
        assert_eq!(with(1, 64), Err(error::RANGE), "past six bits");
        assert_eq!(with(5, 0), Err(error::LENGTH));
        assert_eq!(with(5, 16384 + 16), Err(error::LENGTH));
        assert_eq!(with(7, 1), Err(error::LENGTH), "a reserved word");
        assert_eq!(
            with(3, from + 8),
            Err(error::ALIGNMENT),
            "not congruent mod 16"
        );
        assert_eq!(
            with(3, 0x1_0000),
            Err(error::ALIGNMENT),
            "the remote side below DATA"
        );
        assert_eq!(
            with(4, 0x1_0010),
            Err(error::ALIGNMENT),
            "the local side below DATA"
        );
        assert_eq!(
            with(4, crate::l1::LISTED.end as u32 - 48),
            Err(error::ALIGNMENT),
            "the local side past what a list may name"
        );
        assert!(Mover::B.permits(op::READ_L1));
        assert!(!Mover::NC.permits(op::READ_L1));
    }

    /// `WRITE_L1_MCAST`: a rectangle of Tensix geometry, `start <= end`, no non-memory or DRAM
    /// column inside it; the ranges as `WRITE_L1`'s; and only NC runs it.
    #[test]
    fn a_multicast_sets_a_credit_word_only_whole_and_only_from_one() {
        use super::*;
        let mc = |to: u32, from: u32, len: u32| {
            Entry::decode(
                0xFF,
                [
                    op::WRITE_L1_MCAST,
                    mcast_corners((1, 2), (3, 2)),
                    0,
                    to,
                    from,
                    len,
                    0,
                    0,
                ],
            )
        };
        let (w0, w3) = (credit_word(0), credit_word(3));
        assert_eq!(
            mc(w0, w0, 16),
            Ok(Entry::L1Multicast {
                start: (1, 2),
                end: (3, 2),
                to: w0,
                from: w0,
                len: 16,
                run: false,
            })
        );
        assert_eq!(mc(w3, w0, 16).map(|_| ()), Ok(()));
        // Not a whole word, not word-aligned, from the arena, or past the words: refused.
        assert_eq!(mc(w0, w0, 32), Err(error::ALIGNMENT));
        assert_eq!(mc(w0, w0, 4), Err(error::ALIGNMENT));
        assert_eq!(mc(w0 + 4, w0 + 4, 16), Err(error::ALIGNMENT));
        assert_eq!(mc(w0, 0x4_0000, 16), Err(error::ALIGNMENT));
        assert_eq!(mc(0x4_0000, w0, 16), Err(error::ALIGNMENT));
        let past = credit_word(CREDIT_WORDS - 1) + 16;
        assert_eq!(mc(past, past, 16), Err(error::ALIGNMENT));
    }

    /// A multicast entry may move a strip of up to [`MCAST_LEN_MAX`] bytes (NC issues it as
    /// requests of at most 16 KiB), its whole range inside the listed window; past either, refused.
    #[test]
    fn a_multicast_moves_a_strip_of_requests_in_one_entry() {
        use super::*;
        let base = crate::l1::LISTED.base as u32;
        let mc = |to: u32, from: u32, len: u32| {
            Entry::decode(
                0xFF,
                [
                    op::WRITE_L1_MCAST,
                    mcast_corners((1, 2), (7, 2)),
                    0,
                    to,
                    from,
                    len,
                    MCAST_RUN_ACKS,
                    0,
                ],
            )
        };
        let half = MCAST_LEN_MAX;
        assert!(matches!(
            mc(base + half, base, half),
            Ok(Entry::L1Multicast { len, run: true, .. }) if len == MCAST_LEN_MAX
        ));
        assert_eq!(mc(base + 135_168, base, 135_168).map(|_| ()), Ok(()));
        assert_eq!(
            mc(base + 2 * half, base, half + 16),
            Err(error::LENGTH),
            "past the most an entry moves"
        );
        let end = crate::l1::LISTED.end as u32;
        assert_eq!(
            mc(end - half + 16, base, half),
            Err(error::ALIGNMENT),
            "its range past the listed window"
        );
    }

    #[test]
    fn a_multicast_decodes_only_over_tensix_columns() {
        use super::*;
        let to = crate::l1::LISTED.end as u32 - 4096;
        let mc = |s: (u8, u8), e: (u8, u8), len: u32| {
            Entry::decode(
                0xFF,
                [
                    op::WRITE_L1_MCAST,
                    mcast_corners(s, e),
                    0,
                    to,
                    0x4_0000,
                    len,
                    0,
                    0,
                ],
            )
        };
        assert_eq!(
            mc((1, 2), (7, 11), 64),
            Ok(Entry::L1Multicast {
                start: (1, 2),
                end: (7, 11),
                to,
                from: 0x4_0000,
                len: 64,
                run: false,
            })
        );
        assert_eq!(mc((10, 2), (14, 11), 4096).map(|_| ()), Ok(()));
        let flagged = |w6: u32| {
            Entry::decode(
                0xFF,
                [
                    op::WRITE_L1_MCAST,
                    mcast_corners((1, 2), (2, 2)),
                    0,
                    to,
                    0x4_0000,
                    64,
                    w6,
                    0,
                ],
            )
        };
        assert!(matches!(
            flagged(MCAST_RUN_ACKS),
            Ok(Entry::L1Multicast { run: true, .. })
        ));
        assert_eq!(
            flagged(2),
            Err(error::LENGTH),
            "a bit word 6 does not define"
        );
        assert_eq!(flagged(MCAST_RUN_ACKS | 1 << 31), Err(error::LENGTH));
        assert_eq!(
            mc((7, 2), (10, 2), 64),
            Err(error::RANGE),
            "across columns 8 and 9"
        );
        assert_eq!(
            mc((0, 2), (3, 2), 64),
            Err(error::RANGE),
            "from the DRAM column"
        );
        assert_eq!(
            mc((3, 1), (3, 4), 64),
            Err(error::RANGE),
            "above the Tensix rows"
        );
        assert_eq!(mc((4, 4), (3, 4), 64), Err(error::RANGE), "reversed");
        assert_eq!(mc((3, 4), (4, 4), 0), Err(error::LENGTH));
        assert!(Mover::NC.permits(op::WRITE_L1_MCAST));
        assert!(!Mover::B.permits(op::WRITE_L1_MCAST));
    }

    /// Word 4 of a `BARRIER` says whether the unit arrives (0, as every barrier did before
    /// the wait-only form) or only waits (1); anything else, or a word past it, is refused.
    #[test]
    fn a_barrier_arrives_or_only_waits_and_nothing_else() {
        use super::*;
        let decode = |w4: u32, w5: u32| Entry::decode(0xFF, [op::BARRIER, 7, 1, 2, w4, w5, 0, 0]);
        assert_eq!(
            decode(0, 0),
            Ok(Entry::Barrier {
                target: 7,
                x: 1,
                y: 2,
                arrive: true,
                release: false,
            })
        );
        assert_eq!(
            decode(1, 0),
            Ok(Entry::Barrier {
                target: 7,
                x: 1,
                y: 2,
                arrive: false,
                release: false,
            })
        );
        assert_eq!(decode(2, 0), Err(error::OP));
        // A wait may say how many barriers it stands for; an arrival may not.
        assert!(decode(1, 3).is_ok());
        assert_eq!(decode(1, 0x1_0000), Err(error::OP));
        assert_eq!(decode(0, 1), Err(error::OP));
        // Word 6: 1 waits for the coordinator's release; nothing else, and word 7 zero.
        let word = |w6: u32, w7: u32| Entry::decode(0xFF, [op::BARRIER, 7, 1, 2, 0, 0, w6, w7]);
        assert_eq!(
            word(1, 0),
            Ok(Entry::Barrier {
                target: 7,
                x: 1,
                y: 2,
                arrive: true,
                release: true,
            })
        );
        assert_eq!(word(2, 0), Err(error::OP));
        assert_eq!(word(0, 1), Err(error::OP));
    }

    /// Every entry that names L1 may name the trace arena -- `DATA`, the capture-only arena and
    /// the program slots, where a trace's capture plans -- and nothing past it: placed at the
    /// capture-only arena's start, the program slots' start and their last slot, each decodes; at
    /// the mailboxes' base, none does (`docs/guide/l1-residency.md`).
    #[test]
    fn entries_name_the_trace_arena_and_not_the_mailboxes() {
        use super::*;
        use crate::l1::{CAPTURE_ONLY, DATA, MAILBOXES, PROGRAMS};
        let local = DATA.base as u32 + 0x2_0000;
        // Each entry kind with `at` in the one place it names L1 the test moves.
        let entries = |at: u32| {
            [
                [op::CHECK_FLAGS, at, 32, 32, 0, 0, 0, 0],
                [op::COMPACT, at, local, local, 1024, 0, 512, 0],
                [op::COMPACT, local, at, local, 1024, 0, 512, 0],
                [op::COMPACT, local, local, at, 1024, 0, 512, 0],
                [op::COPY_WORDS, local, at, 16, 4, 4, 0, 0],
                [op::COPY_WORDS, at, local, 16, 4, 4, 0, 0],
                [op::COPY_HALFWORDS, local, at, 16, 2, 2, 0, 0],
                [op::WRITE_L1, 4, 4, at, local, 64, 0, 0],
                [op::WRITE_L1, 4, 4, local, at, 64, 0, 0],
                [op::READ_L1, 5, 4, at, local, 64, 0, 0],
                [op::READ_L1, 5, 4, local, at, 64, 0, 0],
                [
                    op::WRITE_L1_MCAST,
                    mcast_corners((1, 2), (2, 3)),
                    0,
                    at,
                    local,
                    64,
                    0,
                    0,
                ],
                [op::INDEX_PICK, at, local, local + 0x1040, 35, 32, 32, 4],
                [op::INDEX_PICK, local, at, local + 0x1040, 35, 32, 32, 4],
                [op::INDEX_PICK, local, local + 0x1040, at, 35, 32, 32, 4],
            ]
        };
        let last = (PROGRAMS.end - TILE_SLOT) as u32;
        for at in [CAPTURE_ONLY.base as u32, PROGRAMS.base as u32, last] {
            for e in entries(at) {
                assert!(Entry::decode(0xFF, e).is_ok(), "{at:#x}: {e:x?}");
            }
        }
        for e in entries(MAILBOXES.base as u32) {
            assert_eq!(Entry::decode(0xFF, e), Err(error::ALIGNMENT), "{e:x?}");
        }
    }

    #[test]
    fn resident_index_selection_checks_every_slot_and_geometry() {
        use super::*;
        let at = crate::l1::DATA.base as u32;
        for bytes in [2, 4] {
            let valid = [
                op::INDEX_PICK,
                at,
                at + 0x1040,
                at + 0x2080,
                35,
                32,
                32,
                bytes,
            ];
            assert!(matches!(
                Entry::decode(0xff, valid),
                Ok(Entry::IndexPick { .. })
            ));
            for (field, value) in [
                (4, 0),
                (4, i32::MAX as u32 + 1),
                (5, 35),
                (5, 1),
                (6, 0),
                (6, 33),
                (7, 1),
                (7, index_pick_flags(bytes, 33, 1)),
                (7, index_pick_flags(bytes, 1, 33)),
                (7, bytes | 1 << 24),
            ] {
                let mut invalid = valid;
                invalid[field] = value;
                assert_eq!(Entry::decode(0xff, invalid), Err(error::LENGTH));
            }
            for field in 1..=3 {
                let mut invalid = valid;
                invalid[field] += 1;
                assert_eq!(Entry::decode(0xff, invalid), Err(error::ALIGNMENT));
                invalid[field] = crate::l1::LISTED.end as u32 - 64;
                assert_eq!(Entry::decode(0xff, invalid), Err(error::ALIGNMENT));
            }
        }
        assert!(Mover::B.permits(op::INDEX_PICK));
        assert!(!Mover::NC.permits(op::INDEX_PICK));
    }

    #[test]
    fn local_word_copies_are_checked_and_reader_owned() {
        use super::*;
        let at = crate::l1::DATA.base as u32;
        let entry = [op::COPY_WORDS, at, at + 4096, 16, 4, 4, 0, 0];
        assert!(matches!(
            Entry::decode(0xff, entry),
            Ok(Entry::CopyWords { count: 16, .. })
        ));
        assert!(Mover::B.permits(op::COPY_WORDS));
        assert!(!Mover::NC.permits(op::COPY_WORDS));
        for (index, value) in [
            (1, at + 1),
            (2, crate::l1::LISTED.end as u32),
            (3, 0),
            (3, 1025),
            (4, 3),
            (5, u32::MAX),
            (6, 1),
            (6, op::COPY_REPS_MAX + 1),
            (7, op::copy_rep_strides(64, 64)),
        ] {
            let mut bad = entry;
            bad[index] = value;
            assert!(Entry::decode(0xff, bad).is_err());
        }
        // Valid 2-D word and halfword copies.
        let rep = [
            op::COPY_WORDS,
            at,
            at + 4096,
            8,
            4,
            4,
            16,
            op::copy_rep_strides(256, 64),
        ];
        assert_eq!(
            Entry::decode(0xff, rep),
            Ok(Entry::CopyWords {
                src: at,
                dst: at + 4096,
                count: 8,
                src_stride: 4,
                dst_stride: 4,
                reps: 16,
                src_rep: 256,
                dst_rep: 64,
                halfwords: false,
            })
        );
        // Misaligned rep step and overflow past LISTED are refused.
        let mut bad_align = rep;
        bad_align[7] = op::copy_rep_strides(258, 64);
        assert_eq!(Entry::decode(0xff, bad_align), Err(error::ALIGNMENT));
        let mut bad_end = rep;
        bad_end[2] = crate::l1::LISTED.end as u32 - 64;
        assert_eq!(Entry::decode(0xff, bad_end), Err(error::ALIGNMENT));
    }

    #[test]
    fn host_moves_decode_only_inside_the_host_windows() {
        use super::*;
        let iatu = 0x1000_0000_0000_0000u64;
        let e = |op, host: u64, l1: u32, len: u32| {
            Entry::decode(
                0xFF,
                [op, host as u32, (host >> 32) as u32, 0, l1, len, 0, 0],
            )
        };
        assert_eq!(
            e(op::HOST_READ, iatu + 0x40, 0x2_0040, 4096),
            Ok(Entry::Host {
                write: false,
                host_lo: 0x40,
                host_hi: 0x1000_0000,
                l1: 0x2_0040,
                len: 4096
            })
        );
        assert!(matches!(
            e(op::HOST_WRITE, 0x1_4000_0000, 0x2_0000, 64),
            Ok(Entry::Host { write: true, .. })
        ));
        // The PCIe controller's DBI, its serdes configuration, an unused
        // window: refused.
        for host in [
            0xF800_0000_0000_0000u64,
            0xFFFF_FFFF_E000_0000,
            0x2000_0000_0000_0000,
        ] {
            assert_eq!(
                e(op::HOST_WRITE, host, 0x2_0000, 64),
                Err(error::OP),
                "{host:#x}"
            );
        }
        assert_eq!(e(op::HOST_READ, iatu, 0x2_0000, 0), Err(error::LENGTH));
        assert_eq!(
            e(op::HOST_READ, iatu + 16, 0x2_0000, 64),
            Err(error::ALIGNMENT)
        );
        assert_eq!(
            e(op::HOST_READ, iatu, crate::tensix::L1_SIZE as u32 - 64, 128),
            Err(error::ALIGNMENT)
        );
        // Across a 4 GiB boundary of the host address.
        assert_eq!(
            e(op::HOST_READ, iatu + 0xFFFF_FFC0, 0x2_0000, 128),
            Err(error::ALIGNMENT)
        );
        let mut extra = [op::HOST_READ, 0, 0x1000_0000, 0, 0x2_0000, 64, 0, 0];
        extra[3] = 1;
        assert_eq!(Entry::decode(0xFF, extra), Err(error::OP));
    }

    #[test]
    fn launch_and_kernel_wait_decode_as_kernel_halves() {
        use super::*;
        let at = crate::l1::PROGRAM_CACHE.base as u32;
        let launch = [op::LAUNCH, 7, at, 4, 0, 0, at + 64, 8];
        assert_eq!(
            Entry::decode(0xFF, launch),
            Ok(Entry::Launch {
                generation: 7,
                programs: [(at, 4), (0, 0), (at + 64, 8)],
            })
        );
        assert_eq!(
            Entry::decode(0xFF, [op::KERNEL_WAIT, 7, 0, 0, 0, 0, 0, 0]),
            Ok(Entry::KernelWait { generation: 7 })
        );
        // Generation 0 is "not resident"; a wait carries nothing else.
        let mut zero = launch;
        zero[1] = 0;
        assert_eq!(Entry::decode(0xFF, zero), Err(error::GENERATION));
        assert_eq!(
            Entry::decode(0xFF, [op::KERNEL_WAIT, 0, 0, 0, 0, 0, 0, 0]),
            Err(error::GENERATION)
        );
        assert_eq!(
            Entry::decode(0xFF, [op::KERNEL_WAIT, 7, 1, 0, 0, 0, 0, 0]),
            Err(error::OP)
        );
        // A launch's programs are checked as a kernel's.
        let mut bad = launch;
        bad[2] = 8;
        assert_eq!(Entry::decode(0xFF, bad), Err(error::PROGRAM));
    }

    #[test]
    fn the_nc_stub_jumps_to_the_image() {
        // `lui t0, 0x170` and `jr t0`, as llvm-objdump decodes these words.
        assert_eq!(nc::stub(0x17_0000), [0x0017_02B7, 0x0002_8067]);
        assert_eq!(nc::stub(nc::IMAGE_BASE), [0x0001_A2B7, 0x0002_8067]);
    }

    use super::*;

    const ALL: u32 = 0xFF;

    #[test]
    fn a_good_read_decodes() {
        let d = Descriptor::decode(ALL, op::READ, 3, 2, 0x40, 0x2_0040, 4096).unwrap();
        assert_eq!(d.range.channel().index(), 3);
        assert_eq!((d.range.offset(), d.range.len(), d.port), (0x40, 4096, 2));
    }

    #[test]
    fn face_index_matches_the_four_face_order() {
        assert_eq!(face_index(0, 0), 0);
        assert_eq!(face_index(0, 16), 256);
        assert_eq!(face_index(16, 0), 512);
        assert_eq!(face_index(31, 31), 1023);
        assert_eq!(face_index(1, 2), 18);
    }

    #[test]
    fn b_reads_and_nc_writes() {
        use record::{GATHER, PAD_WRITE, READ_RUN, SCATTER, WRITE_RUN};
        let writes = [op::WRITE, SCATTER, WRITE_RUN, PAD_WRITE];
        let reads = [
            op::READ,
            op::READ_TRANSPOSED,
            op::READ_BROADCAST_COL,
            GATHER,
            READ_RUN,
            record::FILL_PAD,
        ];
        let control = [
            op::FILL,
            op::KERNEL,
            op::LAUNCH,
            op::KERNEL_WAIT,
            op::BARRIER,
            op::POKE,
            op::CALL,
            op::HOST_READ,
            op::HOST_WRITE,
            op::TILIZE,
            op::UNTILIZE,
            op::PAIR,
            op::PAIR_CALL,
            op::RELEASED,
        ];
        let shared = [op::WAIT, op::CB, op::CREDIT, op::WAIT_CREDIT];
        for o in writes {
            assert!(!Mover::B.permits(o) && Mover::NC.permits(o), "{o:#x}");
        }
        for o in reads.into_iter().chain(control) {
            assert!(Mover::B.permits(o) && !Mover::NC.permits(o), "{o:#x}");
        }
        for o in shared {
            assert!(Mover::B.permits(o) && Mover::NC.permits(o), "{o:#x}");
        }
    }

    /// `CREDIT`: a Tensix coordinate, a word of `LISTED`, a value that adds something, the
    /// reserved words zero. `WAIT_CREDIT`: a word of `LISTED`, any target (the count wraps).
    #[test]
    fn credits_decode_only_whole() {
        let word = crate::l1::DATA.base as u32 + 0x40;
        let good = [op::CREDIT, 4, 4, word, 1, 0, 0, 0];
        assert_eq!(
            Entry::decode(ALL, good),
            Ok(Entry::Credit {
                x: 4,
                y: 4,
                addr: word,
                value: 1
            })
        );
        let with = |k: usize, v: u32| {
            let mut e = good;
            e[k] = v;
            Entry::decode(ALL, e)
        };
        assert_eq!(with(4, 0), Err(error::LENGTH), "a credit of nothing");
        assert!(matches!(with(4, u32::MAX), Ok(Entry::Credit { .. })));
        assert_eq!(with(1, 8), Err(error::RANGE), "the non-memory column");
        assert_eq!(with(1, 0x40), Err(error::RANGE));
        assert_eq!(with(3, word + 2), Err(error::ALIGNMENT));
        assert_eq!(
            with(3, MAILBOX_BASE as u32 + 0x60),
            Err(error::ALIGNMENT),
            "a mover's own mailbox, the barrier's counter"
        );
        assert_eq!(with(3, crate::l1::LISTED.end as u32), Err(error::ALIGNMENT));
        // The op-level credit words, each of them and nothing either side.
        for i in 0..CREDIT_WORDS {
            assert!(matches!(with(3, credit_word(i)), Ok(Entry::Credit { .. })));
            let wait = [op::WAIT_CREDIT, credit_word(i), 1, 0, 0, 0, 0, 0];
            assert!(matches!(
                Entry::decode(ALL, wait),
                Ok(Entry::WaitCredit { .. })
            ));
        }
        assert_eq!(with(3, CREDITS as u32 - 4), Err(error::ALIGNMENT));
        assert_eq!(with(3, CREDITS_END as u32), Err(error::ALIGNMENT));
        assert_eq!(with(3, credit_word(0) + 2), Err(error::ALIGNMENT));
        for k in 5..8 {
            assert_eq!(with(k, 1), Err(error::OP));
        }
        let wait = [op::WAIT_CREDIT, word, u32::MAX, 0, 0, 0, 0, 0];
        assert_eq!(
            Entry::decode(ALL, wait),
            Ok(Entry::WaitCredit {
                addr: word,
                target: u32::MAX
            })
        );
        let mut misaligned = wait;
        misaligned[1] = word + 1;
        assert_eq!(Entry::decode(ALL, misaligned), Err(error::ALIGNMENT));
        let mut mailbox = wait;
        mailbox[1] = crate::dataflow::INPUT as u32;
        assert_eq!(
            Entry::decode(ALL, mailbox),
            Err(error::ALIGNMENT),
            "the streams' counters are not a channel's credit word"
        );
        let mut extra = wait;
        extra[3] = 1;
        assert_eq!(Entry::decode(ALL, extra), Err(error::OP));
    }

    /// `SKIP_IF` decodes its word and bound, and refuses a word outside the listed arena, a
    /// misaligned one, or a trailing word set; `dead` is `>=` unsigned; what a skip may step over
    /// is the reads, fills, copies and their records, never a credit, release, barrier, launch,
    /// write or call (the negative controls of `skippable`).
    #[test]
    fn skip_if_decodes_refuses_and_skips_only_data() {
        let at = crate::l1::LISTED.base as u32 + 0x40;
        assert_eq!(
            Entry::decode(ALL, [op::SKIP_IF, at, 7, 0, 0, 0, 0, 0]),
            Ok(Entry::SkipIf { at, bound: 7 })
        );
        for bad in [at + 2, 0x10, crate::l1::LISTED.end as u32] {
            assert_eq!(
                Entry::decode(ALL, [op::SKIP_IF, bad, 7, 0, 0, 0, 0, 0]),
                Err(error::ALIGNMENT),
                "{bad:#x}"
            );
        }
        for k in 3..8 {
            let mut w = [op::SKIP_IF, at, 7, 0, 0, 0, 0, 0];
            w[k] = 1;
            assert_eq!(Entry::decode(ALL, w), Err(error::OP), "word {k}");
        }
        use crate::dataflow::{dead, gate};
        assert!(dead(7, 7) && dead(8, 7) && !dead(6, 7) && dead(u32::MAX, 7) && !dead(7, u32::MAX));
        assert!(dead(0, 0), "a bound of 0 is always dead");
        assert!(gate(0, 0) && gate(at, 3) && !gate(0, 3) && !gate(at + 1, 3) && !gate(0x10, 3));
        for op in [
            op::READ,
            op::READ_TRANSPOSED,
            op::READ_BROADCAST_COL,
            op::FILL,
            op::COPY_WORDS,
            op::INDEX_PICK,
            record::GATHER,
            record::GATHER_INDEXED,
            record::READ_RUN,
            record::SELECT_ROWS,
        ] {
            assert!(skippable(op), "{op:#x}");
        }
        for op in [
            op::CB,
            op::RELEASED,
            op::BARRIER,
            op::KERNEL,
            op::LAUNCH,
            op::KERNEL_WAIT,
            op::CREDIT,
            op::WAIT_CREDIT,
            op::WRITE,
            op::WRITE_L1,
            op::WRITE_L1_MCAST,
            op::CALL,
            op::PAIR,
            op::PAIR_CALL,
            op::SHARED,
            op::SKIP_IF,
            op::POKE,
            op::CHECK_FLAGS,
            op::COMPACT,
            record::SCATTER,
            record::WRITE_RUN,
            record::SCATTER_ROWS,
            record::FILL_PAD,
            record::PAD_WRITE,
            record::POKE_RUN,
        ] {
            assert!(!skippable(op), "{op:#x}");
        }
    }

    #[test]
    fn loop_record_validates_expands_and_refuses_malformed() {
        use super::*;
        let at = crate::l1::LISTED.base as u32 + 0x100;
        let header = loop_header(3, 1, 1, 1);
        let deltas = [
            loop_delta_pos(0, 1),
            64,
            loop_delta_pos(0, 2),
            (-16i32) as u32,
            0,
            0,
            0,
            0,
        ];
        let body = [op::COPY_WORDS, at, at + 4096, 4, 4, 4, 0, 0];
        let block = [header, deltas, body];
        let mut seen = [(0u32, 0u32, 0u32); 3];
        let mut idx = 0usize;
        assert_eq!(
            expand_loop(&block, |e, g| {
                seen[idx] = (e[1], e[2], g);
                idx += 1;
                Ok(())
            }),
            Ok(3)
        );
        assert_eq!(idx, 3);
        assert_eq!(
            seen,
            [
                (at, at + 4096, 0),
                (at + 64, at + 4096 - 16, 1),
                (at + 128, at + 4096 - 32, 2),
            ]
        );
        assert_eq!(entry_span(header), 3);
        assert!(Mover::B.permits(op::LOOP));
        assert!(!Mover::NC.permits(op::LOOP));
        assert!(Entry::decode(ALL, header).is_err());

        // Refusals: reps 0/1/>MAX_EXTENT, nonzero reserved header word, word 0 delta,
        // entry_idx >= body_len, forbidden body op, truncated body.
        for bad_reps in [0, 1, record::MAX_EXTENT + 1] {
            let mut b = block;
            b[0][1] = bad_reps;
            assert_eq!(validate_loop(&b), Err(error::RANGE));
        }
        let mut bad_res = block;
        bad_res[0][5] = 1;
        assert_eq!(validate_loop(&bad_res), Err(error::OP));
        let mut bad_w0 = block;
        bad_w0[1][0] = loop_delta_pos(0, 0);
        assert_eq!(validate_loop(&bad_w0), Err(error::RANGE));
        let mut bad_idx = block;
        bad_idx[1][0] = loop_delta_pos(1, 1);
        assert_eq!(validate_loop(&bad_idx), Err(error::RANGE));
        for forbidden in [
            op::LOOP,
            op::CALL,
            op::PAIR_CALL,
            op::PAIR,
            op::BARRIER,
            op::SKIP_IF,
        ] {
            let b = [loop_header(2, 1, 0, 0), [forbidden, 0, 0, 0, 0, 0, 0, 0]];
            assert_eq!(validate_loop(&b), Err(error::OP));
        }
        let nc_write = [loop_header(2, 1, 0, 0), [op::WRITE, 0, 0, 0, 0, 0, 0, 0]];
        assert_eq!(validate_loop(&nc_write), Err(error::DIRECTION));
        assert_eq!(validate_loop(&block[..2]), Err(error::LENGTH));
        let trunc_rec = [
            loop_header(2, 1, 0, 0),
            [record::GATHER, 0, 0, 0, 0, 0, 0, 0],
        ];
        assert_eq!(validate_loop(&trunc_rec), Err(error::LENGTH));
    }

    #[test]
    fn retired_peer_ops_are_refused() {
        // `SIGNAL` and `WAIT_PEER` (12 and 13) had their own entries once, and
        // `CALL_BODY` (0x4B) called a layer body until layer sub-traces retired.
        for retired in [12, 13, 0x4B] {
            assert!(Entry::decode(ALL, [retired, 0, 1, 0, 0, 0, 0, 0]).is_err());
        }
    }

    #[test]
    fn list_entries_decode_and_refuse() {
        let e = Entry::decode(
            ALL,
            [
                op::READ_TRANSPOSED,
                2,
                0,
                0x1040,
                0x2_0010,
                TILE_SLOT as u32,
                0,
                0,
            ],
        )
        .unwrap();
        let Entry::Move {
            descriptor,
            transform,
        } = e
        else {
            panic!("{e:?}")
        };
        assert_eq!(transform, Transform::Transpose);
        let b = Entry::decode(
            ALL,
            [
                op::READ_BROADCAST_COL,
                2,
                0,
                0x1040,
                0x2_0010,
                TILE_SLOT as u32,
                0,
                0,
            ],
        )
        .unwrap();
        assert!(matches!(
            b,
            Entry::Move {
                transform: Transform::BroadcastCol0,
                ..
            }
        ));
        assert_eq!(
            (descriptor.l1, descriptor.range.offset()),
            (0x2_0010, 0x1040)
        );
        // A transposed read is one whole slot, 64-aligned in DRAM (the scratch is).
        assert!(Entry::decode(
            ALL,
            [op::READ_TRANSPOSED, 2, 0, 0x1040, 0x2_0000, 4096, 0, 0]
        )
        .is_err());
        assert!(Entry::decode(
            ALL,
            [
                op::READ_TRANSPOSED,
                2,
                0,
                0x1010,
                0x2_0000,
                TILE_SLOT as u32,
                0,
                0
            ]
        )
        .is_err());
        // No lists inside lists.
        assert_eq!(
            Entry::decode(ALL, [op::LIST, 0, 0, 0, 0, 1, 0, 0]),
            Err(error::OP)
        );
        let w = Entry::decode(ALL, [op::WRITE, 1, 1, 0x40, 0x2_0040, 64, 0, 0]).unwrap();
        assert!(matches!(
            w,
            Entry::Move {
                transform: Transform::None,
                ..
            }
        ));
        // A fill: a slot inside L1 and a region, nothing else.
        let fill = [
            op::FILL,
            0xff80_0000,
            fill::param(5, 32),
            0x2_0000,
            0,
            0,
            0,
            0,
        ];
        assert_eq!(
            Entry::decode(ALL, fill),
            Ok(Entry::Fill {
                value: 0xff80_0000,
                param: fill::param(5, 32),
                dst: 0x2_0000,
                halfwords: false
            })
        );
        let half = [
            op::FILL_HALFWORDS,
            0x7fc1,
            fill::param(3, 7),
            0x2_0000,
            0,
            0,
            0,
            0,
        ];
        assert!(matches!(
            Entry::decode(ALL, half),
            Ok(Entry::Fill {
                halfwords: true,
                ..
            })
        ));
        let mut bad_half = half;
        bad_half[1] = 0x1_0000;
        assert!(Entry::decode(ALL, bad_half).is_err());
        let mut end_half = half;
        end_half[3] = (crate::tensix::L1_SIZE - BF16_TILE_SLOT) as u32;
        assert!(Entry::decode(ALL, end_half).is_ok());
        end_half[3] += 16;
        assert!(Entry::decode(ALL, end_half).is_err());
        let copy_half = [op::COPY_HALFWORDS, 0x2_0012, 0x2_1052, 1024, 0, 2, 0, 0];
        assert!(matches!(
            Entry::decode(ALL, copy_half),
            Ok(Entry::CopyWords {
                halfwords: true,
                ..
            })
        ));
        for opcode in [op::COPY_HALFWORDS, op::FILL_HALFWORDS] {
            assert!(Mover::B.permits(opcode));
            assert!(!Mover::NC.permits(opcode));
        }
        let mut bad_half = copy_half;
        bad_half[1] += 1;
        assert!(Entry::decode(ALL, bad_half).is_err());
        let mut bad_half = copy_half;
        bad_half[2] = crate::l1::LISTED.end as u32 - 2;
        assert!(Entry::decode(ALL, bad_half).is_err());
        let mut bad = fill;
        bad[2] = 0x2000;
        assert_eq!(Entry::decode(ALL, bad), Err(error::OP), "a region past 32");
        let mut bad = fill;
        bad[3] = crate::tensix::L1_SIZE as u32 - 64;
        assert_eq!(Entry::decode(ALL, bad), Err(error::ALIGNMENT));
        let mut bad = fill;
        bad[5] = 1;
        assert_eq!(Entry::decode(ALL, bad), Err(error::OP), "a stray word");
        // No arithmetic: what was `COMPUTE`'s add is a fill's shape now,
        // and the old kinds' words are refused as one.
        assert_eq!(
            Entry::decode(ALL, [op::FILL, 1, 0, 0x2_0000, 0x2_1040, 0x2_2080, 0, 0]),
            Err(error::OP)
        );
        assert_eq!((fill::extent(0), fill::extent(7)), (32, 7));
        // A kernel entry names a non-zero generation; a wait takes nothing.
        assert_eq!(
            Entry::decode(ALL, [op::KERNEL, 7, 0, 0, 0, 0, 0, 0]),
            Ok(Entry::Kernel {
                generation: 7,
                programs: [(0, 0); 3]
            })
        );
        // Resident programs: inside the cache, aligned, no longer than a slot.
        let at = crate::l1::PROGRAM_CACHE.base as u32;
        assert_eq!(
            Entry::decode(ALL, [op::KERNEL, 7, at, 10, 0, 0, at + 64, 3]),
            Ok(Entry::Kernel {
                generation: 7,
                programs: [(at, 10), (0, 0), (at + 64, 3)]
            })
        );
        // A looped program's length word passes through, flag and all.
        let looped = 10 | crate::mailbox::loops::LOOPED;
        assert_eq!(
            Entry::decode(ALL, [op::KERNEL, 7, at, looped, 0, 0, 0, 0]),
            Ok(Entry::Kernel {
                generation: 7,
                programs: [(at, looped), (0, 0), (0, 0)]
            })
        );
        for bad in [
            [op::KERNEL, 7, 0x2_0000, 10, 0, 0, 0, 0],
            [op::KERNEL, 7, at + 4, 10, 0, 0, 0, 0],
            [
                op::KERNEL,
                7,
                at,
                crate::mailbox::PROGRAM_MAX + 1,
                0,
                0,
                0,
                0,
            ],
            [
                op::KERNEL,
                7,
                crate::tensix::L1_SIZE as u32 - 16,
                8,
                0,
                0,
                0,
                0,
            ],
        ] {
            assert_eq!(Entry::decode(ALL, bad), Err(error::PROGRAM), "{bad:x?}");
        }
        assert_eq!(
            Entry::decode(ALL, [op::KERNEL, 0, 0, 0, 0, 0, 0, 0]),
            Err(error::GENERATION)
        );
        assert_eq!(
            Entry::decode(ALL, [op::WAIT, 0, 0, 0, 0, 0, 0, 0]),
            Ok(Entry::Wait { prefetch: false })
        );
        assert_eq!(
            Entry::decode(ALL, [op::WAIT, WAIT_PREFETCH, 0, 0, 0, 0, 0, 0]),
            Ok(Entry::Wait { prefetch: true })
        );
        assert_eq!(
            Entry::decode(ALL, [op::WAIT, 2, 0, 0, 0, 0, 0, 0]),
            Err(error::RANGE)
        );
    }

    #[test]
    fn every_refusal_has_its_code() {
        let dec = |u, op, ch, p, off, l1, len| Descriptor::decode(u, op, ch, p, off, l1, len);
        assert_eq!(dec(ALL, 3, 0, 0, 0, 0x2_0000, 16), Err(error::OP));
        assert_eq!(dec(ALL, op::READ, 0, 0, 0, 0x2_0000, 0), Err(error::LENGTH));
        assert_eq!(dec(ALL, op::READ, 0, 3, 0, 0x2_0000, 16), Err(error::PORT));
        assert_eq!(dec(ALL, op::READ, 8, 0, 0, 0x2_0000, 16), Err(error::RANGE));
        // A channel the chip did not report cannot be named.
        assert_eq!(
            dec(0xFE, op::READ, 0, 0, 0, 0x2_0000, 16),
            Err(error::RANGE)
        );
        assert_eq!(
            dec(ALL, op::READ, 0, 0, 0xFEFF_FFF0, 0x2_0000, 32),
            Err(error::RANGE)
        );
        // C64 for reads, C16 for writes.
        assert_eq!(
            dec(ALL, op::READ, 0, 0, 0x20, 0x2_0000, 16),
            Err(error::ALIGNMENT)
        );
        assert_eq!(
            dec(ALL, op::READ, 0, 0, 0x10, 0x2_0000, 16),
            Err(error::ALIGNMENT)
        );
        assert!(dec(ALL, op::WRITE, 0, 0, 0x10, 0x2_0010, 16).is_ok());
        assert_eq!(
            dec(ALL, op::WRITE, 0, 0, 0x8, 0x2_0000, 16),
            Err(error::ALIGNMENT)
        );
        // L1 ends at 1.5 MiB.
        assert_eq!(
            dec(
                ALL,
                op::READ,
                0,
                0,
                0,
                crate::tensix::L1_SIZE as u32 - 64,
                128
            ),
            Err(error::ALIGNMENT)
        );
    }

    #[test]
    fn a_window_word_keeps_its_bounds_beside_its_flags() {
        // Without flags, as the word always read.
        assert_eq!(trace_window(7 | 300 << 16), (7, 300, 0));
        assert_eq!(
            trace_window(7 | 300 << 16 | TRACE_WINDOW_LEAD_BARE),
            (7, 300, TRACE_WINDOW_LEAD_BARE)
        );
        assert_eq!(
            trace_window(1 << 16 | TRACE_WINDOW_BARE),
            (0, 1, TRACE_WINDOW_BARE)
        );
        let max = TRACE_WINDOW_OPS - 1;
        let all = max | max << 16 | TRACE_WINDOW_LEAD_BARE | TRACE_WINDOW_BARE;
        assert_eq!(
            trace_window(all),
            (max, max, TRACE_WINDOW_LEAD_BARE | TRACE_WINDOW_BARE)
        );
    }
}
