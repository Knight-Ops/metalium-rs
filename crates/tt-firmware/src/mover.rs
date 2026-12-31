//! The data mover, shared by RISCV B's image (`bin/dm_b.rs`) and RISCV NC's
//! (`bin/dm_nc.rs`). Each binary takes this in as its module `mover` and defines what it reads of the
//! binary: `M`, the `tt_isa::dm::Mover` it is -- the mailbox, list ring, scratch and trace chunk it
//! uses -- and `GATHER_PROBE`. Protocol and layout are `tt_isa::dm`, which the host shares.
//!
//! Each file of `mover/` holds one part. rustc lays functions out by mangled name, module path first,
//! so a file's or a function's name decides where its code lands, and with it the movers' speed
//! (silicon-operating-notes, "RISCV B's code placement"): time a rename as any other change.

#[path = "mover/barrier.rs"]
mod barrier;
#[path = "mover/barrier_stamps.rs"]
mod barrier_stamps;
#[path = "mover/exec.rs"]
mod exec;
#[path = "mover/list.rs"]
mod list;
#[path = "mover/nc_log.rs"]
mod nc_log;
#[path = "mover/op_kinds.rs"]
mod op_kinds;
#[path = "mover/prefetch.rs"]
mod prefetch;
#[path = "mover/reads.rs"]
mod reads;
#[path = "mover/records.rs"]
mod records;
#[path = "mover/replay.rs"]
mod replay;
#[path = "mover/roles.rs"]
mod roles;
#[path = "mover/stamps.rs"]
mod stamps;
#[path = "mover/tiles.rs"]
mod tiles;
#[path = "mover/totals.rs"]
mod totals;
#[path = "mover/writes.rs"]
mod writes;

use crate::M;
use barrier::{settle_end, LAST_RELEASE, NC_SEQ, PENDING, SPLIT, SPLIT_BUILT};
use barrier_stamps::METER;
use list::{run_entries, run_list, run_list_at};
use nc_log::{nc_pair_done, nc_shared_taken, nc_take_pair};
use prefetch::{empty_pump, finish_prefetch, prefetch_cap, AHEAD, OUTER, PUMP_ERROR, READ_TXN};
use reads::READ_TABLE;
use replay::call;
use roles::LAUNCHED;
use stamps::{
    in_window, trace_mode, IN_CALL, READ_MARKED, STAMPS, TRACE_BARRIERS, TRACE_DEPTH, TRACE_WINDOW,
};
use totals::{nc_waited, publish_stalls};
use tt_firmware::{l1_read32, l1_write32, mailbox_word, noc, publish};
use tt_isa::dm::{self, op, Descriptor, MoverError};
use tt_isa::mailbox::offset;
use tt_isa::noc::niu::{Niu, TxnId};
use writes::{run, Writes, WRITES};

const TXN: TxnId = noc::txn(if IS_NC { dm::TXN_NC } else { dm::TXN_B });
/// The barrier's own requests, apart from the moves'.
const BARRIER_TXN: TxnId = noc::txn(3);
/// A barrier release's multicasts: never waited on by ID (`noc::issue_multicast`).
const RELEASE_TXN: TxnId = noc::txn(5);
/// RISCV B's prefetch reads (`record::GatherFlags::PREFETCH`): drained only by a `WAIT` with
/// `dm::WAIT_PREFETCH`, and before a list is reported done.
const PREFETCH_TXN: TxnId = noc::txn(dm::TXN_PREFETCH);

/// RISCV B's trace fetches read ahead (`prefetch::fetch_ahead`): drained only by B, before it runs the
/// chunk they bring and at a list's end.
const FETCH_TXN: TxnId = noc::txn(dm::TXN_FETCH);

/// This mover's credits ([`writes::credit`]): apart from its moves', so the wait for a credit's response
/// is for the credit alone, and from the other mover's, since an ID's count is the tile's NIU's.
const CREDIT_TXN: TxnId = noc::txn(if IS_NC {
    dm::TXN_CREDIT_NC
} else {
    dm::TXN_CREDIT_B
});

fn rd(addr: u64) -> u32 {
    // SAFETY: every address used is an aligned word of the mover's mailbox, its
    // list, its scratch slot, or a destination slot `Entry::decode` placed
    // inside L1.
    unsafe { l1_read32(addr) }
}

fn wr(addr: u64, v: u32) {
    // SAFETY: as `rd`, or the timestamper's `TIMESTAMP` register, where a
    // store only appends an event.
    unsafe { l1_write32(addr, v) }
}

/// Whether this image is RISCV NC's. B is a reader and NC the writer
/// (`dm::Mover::permits`): the write path, and with it every use of NoC #1
/// for writes, is compiled into NC's image alone.
const IS_NC: bool = matches!(M.core, tt_isa::tensix::Core::NC);

/// The entry the other direction would run, which this mover refuses
/// (`Mover::permits`, which the host checks lists against too): NC runs
/// writes, waits and credits only, B everything but GDDR writes. Const, so
/// each image drops the other's arms.
const fn reader_only() -> Result<(), MoverError> {
    if IS_NC {
        Err(MoverError::DIRECTION)
    } else {
        Ok(())
    }
}

/// What the host may change between lists: the in-flight cap, on B split barriers
/// (`dm::SPLIT_BARRIERS`) and, on NC, the NIU the writes go out on.
fn list_settings() {
    noc::set_cap(TXN, rd(M.at(dm::IN_FLIGHT_CAP)));
    if !IS_NC {
        // Nothing is in flight on it: the last list's end drained it.
        noc::set_cap(PREFETCH_TXN, prefetch_cap());
        // No barrier is pending between lists.
        SPLIT.set(SPLIT_BUILT && rd(M.at(dm::SPLIT_BARRIERS)) == 1);
        return;
    }
    let mode = rd(M.at(dm::WRITE_NOC));
    WRITES.set(Writes {
        niu: if mode == dm::write_noc::NOC1 {
            Niu::Noc1
        } else {
            Niu::Noc0
        },
        alternate: mode == dm::write_noc::ALTERNATE,
        ..WRITES.get()
    });
}

/// The tile counter's low word, which ttsim models (divergence row 54). The
/// clock `noc` times waits for room under the in-flight cap with: read only
/// when a request has to wait.
fn wall_clock() -> u32 {
    rd(tt_isa::tensix::timestamper::WALL_CLOCK_L)
}

/// What this image tells the host it can do ([`dm::CAPS`]).
const CAPS: u32 = dm::caps::VALID | if STAMPS { dm::caps::STAMPS } else { 0 };

#[no_mangle]
pub extern "Rust" fn firmware_main() -> ! {
    // Gathering off, as on every role (`tt_firmware::disable_gathering`).
    tt_firmware::disable_gathering();
    // What this image was built to do, before the host's first list.
    wr(M.at(dm::CAPS), CAPS);
    let me = (rd(M.at(dm::MY_X)) as u8, rd(M.at(dm::MY_Y)) as u8);
    // Local data RAM is not zeroed on the simulator (divergence row 25).
    LAUNCHED.set(0);
    LAST_RELEASE.set((0, 0));
    if IS_NC {
        WRITES.set(Writes {
            niu: Niu::Noc0,
            alternate: false,
            me1: noc::me(Niu::Noc1),
        });
    }
    let usable = rd(M.at(dm::USABLE));
    let mut beat: u32 = 0;
    noc::set_clock(wall_clock);
    // Nothing is in flight yet: the prefetch ID's cap, once (`set_cap` resets its room).
    noc::set_cap(PREFETCH_TXN, dm::TILE_IN_FLIGHT_CAP);
    noc::set_cap(FETCH_TXN, dm::TILE_IN_FLIGHT_CAP);
    AHEAD.set(None);
    OUTER.set(None);
    METER.set(false);
    if SPLIT_BUILT {
        SPLIT.set(false);
        PENDING.set(None);
        NC_SEQ.set(0);
    }
    READ_TXN.set(TXN);
    READ_TABLE.set(dm::ReadTable::new(usable));
    empty_pump();
    PUMP_ERROR.set(0);
    READ_MARKED.set(noc::read_bytes());
    if STAMPS {
        TRACE_DEPTH.set(0);
        TRACE_BARRIERS.set(0);
        TRACE_WINDOW.set((0, 0));
        IN_CALL.set(false);
    }
    let mut stalls = noc::stalls();
    loop {
        beat = beat.wrapping_add(1);
        wr(mailbox_word(offset::HEARTBEAT), beat);
        // The host's descriptor arrives over the NoC, which does not invalidate
        // the L0 data cache (MemoryOrdering.md:59): every poll through a fence.
        publish();
        // Compared against DONE in L1 rather than a local copy, so the whole
        // of the mover's state is the mailbox, which the host can read and reset.
        // The queue first: lists the host enqueued, in order, until one
        // fails (which stops the queue until the host restarts the mover).
        let done = rd(M.at(dm::QUEUE_DONE));
        if done != rd(M.at(dm::QUEUE_HEAD)) && rd(M.at(dm::QUEUE_ERROR)) == dm::error::NONE {
            list_settings();
            let slot = rd(M.at(dm::QUEUE_SLOTS) + u64::from(done % dm::QUEUE_LEN) * 4);
            let result = settle_end(me, run_list_at(me, usable, slot & 0xffff, slot >> 16));
            // A list is done when everything it read has landed, prefetches too.
            let pumped = finish_prefetch();
            let result = result.and(pumped);
            publish_stalls(&mut stalls, trace_mode() != 0 && in_window());
            // Everything the list moved has landed before it is reported.
            publish();
            match result {
                Ok(()) => wr(M.at(dm::QUEUE_DONE), done.wrapping_add(1)),
                Err(code) => {
                    wr(M.at(dm::QUEUE_ERROR_AT), done.wrapping_add(1));
                    wr(M.at(dm::QUEUE_ERROR), code.word());
                }
            }
            publish();
            continue;
        }
        let seq = rd(M.at(dm::SEQ));
        if seq == 0 || seq == rd(M.at(dm::DONE)) {
            continue;
        }
        list_settings();
        let result = if nc_shared_taken() {
            let address = u64::from(rd(M.at(dm::L1_ADDR)));
            let count = rd(M.at(dm::LEN));
            if count == 0
                || count > dm::LIST_MAX
                || address % dm::ENTRY_BYTES != 0
                || address < dm::LIST
                || address + u64::from(count) * dm::ENTRY_BYTES
                    > dm::LIST + u64::from(dm::LIST_MAX) * dm::ENTRY_BYTES
            {
                Err(MoverError::RANGE)
            } else {
                run_entries(me, usable, address, count)
            }
        } else if rd(M.at(dm::OP)) == op::CALL && M == dm::Mover::NC {
            let since = nc_take_pair();
            let r = call(
                me,
                usable,
                rd(M.at(dm::CHANNEL)),
                rd(M.at(dm::DRAM_OFFSET)),
                rd(M.at(dm::LEN)),
                0,
                0,
            );
            nc_waited(tt_isa::dataflow::NcWait::Call, since);
            r
        } else if rd(M.at(dm::OP)) == op::LIST {
            run_list(me, usable, rd(M.at(dm::LEN)))
        } else {
            Descriptor::decode(
                usable,
                rd(M.at(dm::OP)),
                rd(M.at(dm::CHANNEL)),
                rd(M.at(dm::PORT)),
                rd(M.at(dm::DRAM_OFFSET)),
                rd(M.at(dm::L1_ADDR)),
                rd(M.at(dm::LEN)),
            )
            .and_then(|d| run(me, d))
        };
        let result = settle_end(me, result);
        let pumped = finish_prefetch();
        let result = result.and(pumped);
        publish_stalls(&mut stalls, trace_mode() != 0 && in_window());
        if let Err(code) = result {
            if matches!(rd(M.at(dm::OP)), op::SHARED | op::CALL) {
                tt_firmware::dataflow::abort_with(code);
            }
        }
        wr(
            M.at(dm::ERROR),
            result.err().map_or(dm::error::NONE, MoverError::word),
        );
        // The data is in L1 (a read) or acknowledged by the DRAM tile (a write,
        // response-marked) before DONE is published.
        nc_pair_done();
        wr(M.at(dm::DONE), seq);
        publish();
    }
}
