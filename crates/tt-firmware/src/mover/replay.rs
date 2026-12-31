//! A trace's replay from GDDR (`dm::op::CALL`), and the pairs RISCV B runs with NC in it.

use super::barrier::{
    before_fetch, is_pending, poll_release, settle, NC_SEQ, PENDING, SPLIT_BUILT,
};
use super::exec::exec;
use super::list::{run_entries, run_entries_based, DEAD};
use super::nc_log::arm_nc_log;
use super::prefetch::{pump, read_ahead, take_ahead, OUTER, PUMP_TURN, SCANNED};
use super::stamps::{
    begin_trace_scope, end_trace_scope, trace_mode, wait_begin, wait_end, IN_CALL, STAMPS,
    TRACE_DEPTH,
};
use super::totals::{nc_clock, nc_waited};
use super::writes::issue_via;
use super::{rd, wr, IS_NC, TXN};
use crate::M;
use tt_firmware::{noc, publish, LocalCell};
use tt_isa::dm::{self, op, Descriptor, MoverError};
use tt_isa::mailbox::{offset, status};
use tt_isa::noc::niu::Niu;

pub(super) static CALL_BASE: LocalCell<u32> = LocalCell::new(0);
static PAIR_ACTIVE: LocalCell<bool> = LocalCell::new(false);

fn begin_pair() -> Result<u32, MoverError> {
    if PAIR_ACTIVE.get()
        || rd(dm::Mover::NC.mailbox + offset::STATUS) != status::RUNNING
        || rd(dm::Mover::NC.at(dm::SEQ)) != rd(dm::Mover::NC.at(dm::DONE))
        || rd(dm::Mover::NC.at(dm::QUEUE_HEAD)) != rd(dm::Mover::NC.at(dm::QUEUE_DONE))
    {
        return Err(MoverError::PEER);
    }
    PAIR_ACTIVE.set(true);
    DEAD.set(false);
    if STAMPS {
        arm_nc_log();
    }
    tt_firmware::dataflow::initialize();
    Ok(rd(dm::Mover::NC.at(dm::DONE)).wrapping_add(1).max(1))
}

/// [`finish_pair`] of a pair that failed before NC was told of it ([`settle`]): its roles are
/// aborted, and nothing of NC's is waited for.
#[cold]
#[inline(never)]
fn never_told(result: Result<(), MoverError>) -> Result<(), MoverError> {
    if let Err(code) = result {
        tt_firmware::dataflow::abort_with(code);
    }
    PENDING.set(None);
    NC_SEQ.set(0);
    PAIR_ACTIVE.set(false);
    result
}

#[inline(never)]
fn finish_pair(
    me: (u8, u8),
    sequence: u32,
    result: Result<(), MoverError>,
) -> Result<(), MoverError> {
    // A pair started under a barrier still pending: B waits for it now, which tells NC. One that
    // failed before NC was told has nothing of NC's to wait for.
    let result = if SPLIT_BUILT {
        result.and_then(|()| settle(me))
    } else {
        result
    };
    if SPLIT_BUILT && NC_SEQ.get() != 0 {
        return never_told(result);
    }
    let mut poll = tt_firmware::dataflow::Poll::new();
    let stamped = wait_begin(dm::trace_mode::WRITER_WAIT);
    let result = result.and_then(|()| loop {
        poll.tick()?;
        pump(PUMP_TURN);
        if rd(dm::Mover::NC.at(dm::DONE)) == sequence {
            let error = rd(dm::Mover::NC.at(dm::ERROR));
            return if error == dm::error::NONE {
                Ok(())
            } else {
                Err(MoverError::from_word(error))
            };
        }
    });
    if result.is_ok() {
        wait_end(stamped);
    }
    if let Err(code) = result {
        tt_firmware::dataflow::abort_with(code);
        // NC reads this packet's writer entries out of B's ring and may still
        // be writing GDDR: B's slot is not reported done under it. NC stops at
        // its next credit wait, which sees the abort. Bounded (about 60 ms),
        // since NC may be what hung; the host resets the tile after any
        // failed region either way.
        let mut spins = 0u32;
        while rd(dm::Mover::NC.at(dm::DONE)) != sequence && spins < 1 << 22 {
            publish();
            spins += 1;
        }
    }
    PAIR_ACTIVE.set(false);
    result
}

#[cold]
pub(super) fn pair_shared(
    me: (u8, u8),
    usable: u32,
    reader: u64,
    reader_count: u32,
    writer_count: u32,
) -> Result<(), MoverError> {
    let sequence = begin_pair()?;
    let peer = dm::Mover::NC;
    wr(peer.at(dm::OP), op::SHARED);
    wr(
        peer.at(dm::L1_ADDR),
        (reader + u64::from(reader_count) * dm::ENTRY_BYTES) as u32,
    );
    wr(peer.at(dm::LEN), writer_count);
    publish();
    wr(peer.at(dm::SEQ), sequence);
    publish();
    let result = run_entries(me, usable, reader, reader_count);
    finish_pair(me, sequence, result)
}

#[cold]
pub(super) fn pair_call(
    me: (u8, u8),
    usable: u32,
    reader: [u32; 3],
    writer: [u32; 3],
    _capacity: u16,
    generation_base: u32,
) -> Result<(), MoverError> {
    // The pair's start, stamped as `PAIR_START`; a start that fails leaves its stamp open, which
    // the host drops with the op. Without `STAMPS` nothing is read for it.
    let stamped = wait_begin(dm::trace_mode::PAIR_START);
    let sequence = begin_pair()?;
    let peer = dm::Mover::NC;
    wr(peer.at(dm::OP), op::CALL);
    wr(peer.at(dm::CHANNEL), writer[0]);
    wr(peer.at(dm::DRAM_OFFSET), writer[1]);
    wr(peer.at(dm::LEN), writer[2]);
    publish();
    if is_pending() {
        // Under a pending barrier NC starts only once B has waited ([`settle`]): its writes
        // reach what other units may still use.
        NC_SEQ.set(sequence);
    } else {
        wr(peer.at(dm::SEQ), sequence);
        publish();
    }
    wait_end(stamped);
    let result = call(
        me,
        usable,
        reader[0],
        reader[1],
        reader[2],
        generation_base,
        0,
    );
    // The next pair's first reader chunk, read while B waits for this one's writer.
    if result.is_ok() {
        read_ahead(me, usable, Some(reader[1]));
    }
    finish_pair(me, sequence, result)
}

/// [`dm::op::CALL`]: a trace's entries from GDDR, a chunk at a time into
/// `M.trace_chunk`, each chunk run by the list's own loop ([`run_entries`])
/// once it has landed. What a replay supplies is patched into the chunk first:
/// a top-level `KERNEL`'s generation plus `generation_base`, a `BARRIER`'s
/// target plus `barrier_base`. A `CALL` in a trace is refused, as is a record
/// the capture let cross a chunk.
#[cold]
#[inline(never)]
pub(super) fn call(
    me: (u8, u8),
    usable: u32,
    channel: u32,
    offset: u32,
    count: u32,
    generation_base: u32,
    barrier_base: u32,
) -> Result<(), MoverError> {
    // The outermost call is one stamped scope, its own list begin and end around all its chunks
    // (a `PAIR_CALL`'s reader section runs as a call inside it).
    let scope = trace_mode() != 0 && !IN_CALL.get() && TRACE_DEPTH.get() == 0;
    if scope {
        begin_trace_scope(count);
        IN_CALL.set(true);
    }
    let result = call_chunks(
        me,
        usable,
        channel,
        offset,
        count,
        generation_base,
        barrier_base,
    );
    if scope {
        let result = end_trace_scope(me, count, result);
        IN_CALL.set(false);
        result
    } else {
        result
    }
}

/// [`call`]'s chunks, in order.
fn call_chunks(
    me: (u8, u8),
    usable: u32,
    channel: u32,
    offset: u32,
    count: u32,
    generation_base: u32,
    barrier_base: u32,
) -> Result<(), MoverError> {
    let mut done = 0u32;
    let chunk = if M == dm::Mover::B && !PAIR_ACTIVE.get() {
        tt_isa::dataflow::OUTER_CHUNK
    } else {
        M.trace_chunk
    };
    while done < count {
        let n = (count - done).min(dm::TRACE_CHUNK_ENTRIES);
        let stamped = wait_begin(dm::trace_mode::FETCH);
        let since = nc_clock();
        // A pair's first reader chunk may have been read ahead ([`fetch_ahead`]): then only its
        // wait is left, and the `FETCH` stamp is that wait.
        let ahead = !IS_NC && done == 0 && PAIR_ACTIVE.get() && take_ahead([channel, offset, n]);
        let chunk = if ahead {
            tt_isa::dataflow::AHEAD_CHUNK
        } else {
            chunk
        };
        // Under a pending barrier: the coordinator releases it before a fetch from GDDR, so its
        // release waits for no round trip.
        if is_pending() {
            before_fetch(me, ahead)?;
        }
        if !ahead {
            let read = [
                op::READ,
                channel,
                0,
                offset + done * dm::ENTRY_BYTES as u32,
                chunk as u32,
                n * dm::ENTRY_BYTES as u32,
                0,
                0,
            ];
            if IS_NC {
                let descriptor = Descriptor::decode(
                    usable, read[0], read[1], read[2], read[3], read[4], read[5],
                )?;
                issue_via::<true>(
                    noc::me(Niu::Noc1),
                    descriptor,
                    descriptor.range.channel().port_for(Niu::Noc1, 0),
                )?;
            } else {
                exec(me, usable, read)?;
            }
            noc::wait(TXN);
        }
        nc_waited(tt_isa::dataflow::NcWait::Fetch, since);
        wait_end(stamped);
        // The chunk is in L1, written by the NoC past the L0 cache. Its relative generations and
        // barrier targets are not rewritten here: [`run_entries_based`] adds the bases to each
        // top-level entry as it runs it.
        publish();
        if is_pending() {
            poll_release(me)?;
        }
        // An outer chunk: its first pair's first reader chunk read ahead now.
        let outer = !IS_NC && !PAIR_ACTIVE.get();
        if outer {
            OUTER.set(Some((chunk, n)));
            SCANNED.set(0);
            read_ahead(me, usable, None);
        }
        let previous = CALL_BASE.get();
        CALL_BASE.set(generation_base);
        let result = run_entries_based(me, usable, chunk, n, [generation_base, barrier_base]);
        if outer {
            OUTER.set(None);
        }
        CALL_BASE.set(previous);
        result?;
        done += n;
        wr(
            M.at(dm::TRACE_PROGRESS),
            rd(M.at(dm::TRACE_PROGRESS)).wrapping_add(1),
        );
    }
    Ok(())
}
