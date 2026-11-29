//! The Ethernet-tile image, on RISCV E1: a data mover between chips.
//!
//! Protocol and layout are `tt_isa::eth::mover`, which the host shares. This
//! image is both ends of a link: it sends what the host asks it to, and forwards
//! what its partner sends it. It also keeps the heartbeat, so the host can tell a
//! stuck mover from a dead core.

#![no_std]
#![no_main]

use tt_firmware::{cycles, l1_read32, l1_write32, mailbox_word, noc, publish};
use tt_isa::eth::{self, mover, mover::event, mover::queue};
use tt_isa::mailbox::offset;
use tt_isa::noc::niu::{Command, Endpoint, Niu, TxnId, MAX_REQUEST_BYTES};

const TXN: TxnId = match TxnId::new(1) {
    Some(t) => t,
    None => panic!(),
};

fn rd(addr: u64) -> u32 {
    // SAFETY: every address used is a fixed, aligned word in customer L1 or an
    // Ethernet MMIO register.
    unsafe { l1_read32(addr) }
}

fn wr(addr: u64, v: u32) {
    // SAFETY: as `rd`.
    unsafe { l1_write32(addr, v) }
}

/// Polls before any wait of this image gives up: far past any request's or
/// command's time (a 128 KiB transfer drains in microseconds) and well inside
/// the host's 2-second deadline, so a wait that would never end is reported
/// with its own error code instead of stopping the loop with no word said.
const WAIT_POLLS: u32 = 20_000_000;

/// Wait for TXQ `DATA_QUEUE` to be ready for a command, bounded
/// ([`mover::error::LINK`]). BH-55: `CMD` is read before every `STATUS` read,
/// never `STATUS` back to back (tt-metal `tunneling.h:73-82`).
fn txq_idle() {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let mut polls = 0u32;
    loop {
        let _ = rd(q + eth::txq::CMD);
        if rd(q + eth::txq::STATUS) & eth::txq::STATUS_CMD_ONGOING == 0 {
            return;
        }
        polls += 1;
        if polls > WAIT_POLLS {
            fail(mover::error::LINK);
        }
    }
}

/// Which NIU E1 issues on, and this tile's coordinate as it names it.
#[derive(Copy, Clone)]
struct Nic {
    niu: Niu,
    me: (u8, u8),
}

/// Issue `cmd` through `n`, after waiting (bounded,
/// [`mover::error::NOC_CMD`]) for the initiator to be free.
fn issue(n: Nic, cmd: &Command, refused: u32) {
    let ctrl = n.niu.base() + tt_isa::noc::niu::initiator::CMD_CTRL;
    let mut polls = 0u32;
    while rd(ctrl) & 1 != 0 {
        polls += 1;
        if polls > WAIT_POLLS {
            fail(mover::error::NOC_CMD);
        }
    }
    if noc::issue(n.niu, cmd, n.me, TXN).is_err() {
        fail(refused);
    }
}

/// TT-link-write `len` bytes of local `src` to the partner's `dst`, in chunks.
fn tt_link(src: u64, dst: u64, len: u32) {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let cmd = match eth::TxCommand::L1Write.word(eth::DATA_QUEUE) {
        Some(c) => c,
        None => unreachable!(),
    };
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(mover::TT_LINK_CHUNK);
        txq_idle();
        wr(
            q + eth::txq::TRANSFER_START_ADDR,
            (src + done as u64) as u32,
        );
        wr(q + eth::txq::TRANSFER_SIZE_BYTES, n);
        wr(q + eth::txq::DEST_ADDR, (dst + done as u64) as u32);
        wr(q + eth::txq::CMD, cmd);
        // EthernetTxRx.md: read CMD back before STATUS.
        let _ = rd(q + eth::txq::CMD);
        done += n;
    }
    txq_idle();
}

/// NoC-copy `len` bytes between a Tensix tile and local L1, in 16 KiB requests.
fn noc_copy(me: Nic, tile: (u8, u8, u32), local: u64, len: u32, into_local: bool) {
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(MAX_REQUEST_BYTES);
        let remote = Endpoint {
            x: tile.0,
            y: tile.1,
            addr: tile.2 + done,
        };
        let l = (local + done as u64) as u32;
        let cmd = if into_local {
            Command::Read {
                from: remote,
                to_local: l,
                len: n,
            }
        } else {
            Command::Write {
                from_local: l,
                to: remote,
                len: n,
            }
        };
        issue(me, &cmd, mover::error::ALIGNMENT);
        done += n;
    }
    drain(me);
}

/// Wait for every request under [`TXN`] on `n`'s NIU to complete, bounded
/// ([`mover::error::NOC`], the count left in [`queue::NOC_STUCK`]).
fn drain(n: Nic) {
    drain_or(n, mover::error::NOC);
}

fn drain_or(n: Nic, code: u32) {
    let mut polls = 0u32;
    loop {
        let left = noc::outstanding(n.niu, TXN);
        if left == 0 {
            return;
        }
        polls += 1;
        if polls > WAIT_POLLS {
            wr(queue::NOC_STUCK, u32::from(left));
            fail(code);
        }
    }
}

/// Note the step the loop is in ([`queue::PHASE`]), for a host reading a
/// stalled end.
fn phase(event: u32) {
    wr(queue::PHASE, event);
    publish();
}

/// Record `event` for `seq` in the trace ring, if the host asked
/// (`mover::TRACE`) and there is room. Stamped by this core's own counter.
fn trace(event: u32, seq: u32) {
    phase(event);
    if rd(mover::TRACE) == 0 {
        return;
    }
    let n = rd(mover::TRACE_COUNT);
    if n >= mover::TRACE_EVENTS {
        return;
    }
    let t = cycles();
    let at = mover::TRACE_RING + n as u64 * mover::TRACE_RECORD_BYTES;
    wr(at, event);
    wr(at + 4, seq);
    wr(at + 8, t);
    wr(at + 12, 0);
    wr(mover::TRACE_COUNT, n + 1);
}

fn fail(code: u32) -> ! {
    wr(mover::ERROR, code);
    publish();
    tt_firmware::fail(code)
}

/// One transfer's words, from a host descriptor or a queue entry.
struct Transfer {
    src: (u32, u32, u32),
    len: u32,
    dst: (u32, u32, u32),
    /// Record words 5 and 6 (`mover::SIGNAL_VALID`).
    signal: (u32, u32),
}

/// The host's send descriptor.
fn descriptor() -> Transfer {
    Transfer {
        src: (
            rd(mover::SEND_SRC_X),
            rd(mover::SEND_SRC_Y),
            rd(mover::SEND_SRC_ADDR),
        ),
        len: rd(mover::SEND_LEN),
        dst: (
            rd(mover::SEND_DST_X),
            rd(mover::SEND_DST_Y),
            rd(mover::SEND_DST_ADDR),
        ),
        signal: (0, 0),
    }
}

/// Entry `i` of the queue's list.
fn entry(i: u32) -> Transfer {
    let at = queue::LIST + u64::from(i) * queue::ENTRY_BYTES;
    let xy = |w: u32| (w & 0xFF, (w >> 8) & 0xFF);
    let (sx, sy) = xy(rd(at + queue::SRC_XY));
    let (dx, dy) = xy(rd(at + queue::DST_XY));
    Transfer {
        src: (sx, sy, rd(at + queue::SRC_ADDR)),
        len: rd(at + queue::LENGTH),
        dst: (dx, dy, rd(at + queue::DST_ADDR)),
        signal: (rd(at + queue::SIGNAL), rd(at + queue::SIGNAL_ADDR)),
    }
}

/// The NIU's outstanding count is 8 bits wide, so a long vectored transfer
/// waits after every `BATCH_REQUESTS` requests.
const BATCH_REQUESTS: u32 = 64;

/// Issue one NoC copy of `len` bytes between `tile` and local L1, in 16 KiB
/// requests, without waiting for it, but never with more than
/// [`BATCH_REQUESTS`] outstanding (`in_flight`: requests since the last wait).
fn noc_issue(
    me: Nic,
    tile: (u8, u8, u32),
    local: u64,
    len: u32,
    into_local: bool,
    in_flight: &mut u32,
) {
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(MAX_REQUEST_BYTES);
        let remote = Endpoint {
            x: tile.0,
            y: tile.1,
            addr: tile.2 + done,
        };
        let l = (local + done as u64) as u32;
        let cmd = if into_local {
            Command::Read {
                from: remote,
                to_local: l,
                len: n,
            }
        } else {
            Command::Write {
                from_local: l,
                to: remote,
                len: n,
            }
        };
        issue(me, &cmd, mover::error::ALIGNMENT);
        *in_flight += 1;
        if *in_flight >= BATCH_REQUESTS {
            drain(me);
            *in_flight = 0;
        }
        done += n;
    }
}

/// One piece of a vectored entry: `(src (x, y, addr), stage_off, len, dst
/// (x, y, addr))`, its words read from `at`.
#[allow(clippy::type_complexity)]
fn piece(at: u64) -> ((u8, u8, u32), u32, u32, (u8, u8, u32)) {
    let xy = |w: u32| ((w & 0xFF) as u8, ((w >> 8) & 0xFF) as u8);
    let (sx, sy) = xy(rd(at + queue::PIECE_SRC_XY));
    let (dx, dy) = xy(rd(at + queue::PIECE_DST_XY));
    (
        (sx, sy, rd(at + queue::PIECE_SRC_ADDR)),
        rd(at + queue::PIECE_STAGE_OFF),
        rd(at + queue::PIECE_LEN),
        (dx, dy, rd(at + queue::PIECE_DST_ADDR)),
    )
}

/// The checks every piece passes before any of its bytes move.
fn check_piece(off: u32, len: u32, room: u32, src: u32, dst: u32) {
    if len == 0 || len % 16 != 0 || off % 16 != 0 || off.checked_add(len).is_none_or(|e| e > room) {
        fail(mover::error::LENGTH);
    }
    if src % 16 != 0 || dst % 16 != 0 {
        fail(mover::error::ALIGNMENT);
    }
}

/// A vectored entry's send: every piece read into the stage at its offset,
/// the pieces appended after `data` bytes, one TT-link transfer of it all.
fn send_vectored(me: Nic, seq: u32, t: &Transfer) {
    trace(event::SEND_PICKUP, seq);
    let (first, n, data) = (t.src.2, t.dst.2, t.len);
    let table = u64::from(n) * queue::PIECE_BYTES;
    if n == 0
        || first.checked_add(n).is_none_or(|e| e > queue::PIECES_MAX)
        || data % 16 != 0
        || u64::from(data) + table > u64::from(mover::MAX_LEN)
    {
        fail(mover::error::LENGTH);
    }
    let mut in_flight = 0;
    for i in 0..n {
        let at = queue::PIECES + u64::from(first + i) * queue::PIECE_BYTES;
        let (src, off, len, dst) = piece(at);
        check_piece(off, len, data, src.2, dst.2);
        noc_issue(me, src, mover::TX_STAGE + u64::from(off), len, true, &mut in_flight);
        let to = mover::TX_STAGE + u64::from(data) + u64::from(i) * queue::PIECE_BYTES;
        for w in 0..queue::PIECE_BYTES / 4 {
            wr(to + w * 4, rd(at + w * 4));
        }
    }
    drain(me);
    trace(event::NOC_IN_DONE, seq);
    let total = data + n * queue::PIECE_BYTES as u32;
    tt_link(mover::TX_STAGE, mover::RX_LAND, total);
    trace(event::DATA_SENT, seq);
    let record = [seq, total, queue::VECTORED, n, data, t.signal.0, t.signal.1, seq];
    finish_send(seq, &record);
}

/// A vectored record's receive: every piece written from the landing buffer
/// to its destination.
fn receive_vectored(me: Nic, seq: u32, total: u32) {
    let (n, data) = (rd(mover::INBOX + 12), rd(mover::INBOX + 16));
    if u64::from(data) + u64::from(n) * queue::PIECE_BYTES != u64::from(total) {
        fail(mover::error::LENGTH);
    }
    let mut in_flight = 0;
    for i in 0..n {
        let at = mover::RX_LAND + u64::from(data) + u64::from(i) * queue::PIECE_BYTES;
        let (src, off, len, dst) = piece(at);
        check_piece(off, len, data, src.2, dst.2);
        noc_issue(me, dst, mover::RX_LAND + u64::from(off), len, false, &mut in_flight);
    }
    drain(me);
    trace(event::NOC_OUT_DONE, seq);
}

fn send(me: Nic, seq: u32, t: &Transfer) {
    if t.src.0 == queue::VECTORED {
        return send_vectored(me, seq, t);
    }
    trace(event::SEND_PICKUP, seq);
    let len = t.len;
    if len == 0 || len % 16 != 0 || len > mover::MAX_LEN {
        fail(mover::error::LENGTH);
    }
    let (sx, sy, sa) = t.src;
    if sx != mover::NO_TILE {
        if sa % 16 != 0 {
            fail(mover::error::ALIGNMENT);
        }
        noc_copy(me, (sx as u8, sy as u8, sa), mover::TX_STAGE, len, true);
        trace(event::NOC_IN_DONE, seq);
    }
    tt_link(mover::TX_STAGE, mover::RX_LAND, len);
    trace(event::DATA_SENT, seq);
    let record = [seq, len, t.dst.0, t.dst.1, t.dst.2, t.signal.0, t.signal.1, seq];
    finish_send(seq, &record);
}

/// Send `record` after its data, and publish the send.
fn finish_send(seq: u32, record: &[u32; 8]) {
    for (i, w) in record.iter().enumerate() {
        wr(mover::RECORD_STAGE + i as u64 * 4, *w);
    }
    publish();
    tt_link(
        mover::RECORD_STAGE,
        mover::INBOX,
        mover::RECORD_BYTES as u32,
    );
    trace(event::RECORD_SENT, seq);
    wr(mover::SENT, seq);
    publish();
}

/// The queue's doorbell: [`queue::READY`], or a word of another tile's L1
/// read over the NoC.
fn doorbell(me: Nic) -> u32 {
    let x = rd(queue::DOORBELL_X);
    if x == mover::NO_TILE {
        return rd(queue::READY);
    }
    phase(event::DOORBELL);
    let addr = rd(queue::DOORBELL_ADDR);
    let unit = addr & !15;
    let cmd = Command::Read {
        from: Endpoint {
            x: x as u8,
            y: rd(queue::DOORBELL_Y) as u8,
            addr: unit,
        },
        to_local: queue::POLL as u32,
        len: 16,
    };
    issue(me, &cmd, mover::error::ALIGNMENT);
    drain(me);
    publish();
    rd(queue::POLL + u64::from(addr - unit))
}

/// The receiver's signal, once the data it names is written.
fn signal(me: Nic, word: u32, addr: u32) {
    if word & mover::SIGNAL_VALID == 0 {
        return;
    }
    if word & mover::SIGNAL_SELF != 0 {
        if !queue::is_self_signal_word(u64::from(addr)) {
            fail(mover::error::SIGNAL);
        }
        wr(u64::from(addr), rd(u64::from(addr)).wrapping_add(1));
    } else {
        let cmd = Command::AtomicIncrement {
            to: Endpoint {
                x: (word & 0xFF) as u8,
                y: ((word >> 8) & 0xFF) as u8,
                addr,
            },
            value: 1,
            ret_local: queue::ATOMIC_RETURN as u32,
        };
        issue(me, &cmd, mover::error::SIGNAL);
        drain(me);
        publish();
        // The old value the increment returned: where this E1 is the word's
        // only incrementer, each is the last plus one.
        let old = rd(queue::ATOMIC_RETURN + u64::from(addr & 0xC));
        let prev = rd(queue::LAST_OLD);
        if rd(queue::SIGNALLED) != 0 && old != prev.wrapping_add(1) {
            let n = rd(queue::ANOMALIES);
            if n == 0 {
                wr(queue::ANOMALY_PREV, prev);
                wr(queue::ANOMALY_OLD, old);
            }
            wr(queue::ANOMALIES, n.wrapping_add(1));
        }
        wr(queue::LAST_OLD, old);
    }
    wr(queue::SIGNALLED, rd(queue::SIGNALLED).wrapping_add(1));
}

fn receive(me: Nic, seq: u32) {
    trace(event::RECORD_SEEN, seq);
    let len = rd(mover::INBOX + 4);
    if len == 0 || len % 16 != 0 || len > mover::MAX_LEN {
        fail(mover::error::LENGTH);
    }
    // Every data packet was accepted before the record (TT-link is in order);
    // once none of the RX queue's writes are outstanding, all of them are in
    // L1. Bounded, so a queue that never drains is reported, not hung on.
    if rd(mover::LANDING_WAIT) != 0 {
        let outstanding = eth::rxq_base(eth::DATA_QUEUE) + eth::rxq::OUTSTANDING_WR_CNT;
        let mut tries = 0u32;
        while rd(outstanding) != 0 {
            tries += 1;
            if tries > 10_000_000 {
                fail(mover::error::LANDING);
            }
        }
    }
    trace(event::LANDED, seq);
    let (dx, dy, da) = (
        rd(mover::INBOX + 8),
        rd(mover::INBOX + 12),
        rd(mover::INBOX + 16),
    );
    if dx == queue::VECTORED {
        receive_vectored(me, seq, len);
    } else if dx != mover::NO_TILE {
        if da % 16 != 0 {
            fail(mover::error::ALIGNMENT);
        }
        noc_copy(me, (dx as u8, dy as u8, da), mover::RX_LAND, len, false);
        trace(event::NOC_OUT_DONE, seq);
    }
    // The data's writes have been acknowledged (`noc_copy` waits), so the
    // signal, a separate request, cannot overtake them.
    signal(me, rd(mover::INBOX + 20), rd(mover::INBOX + 24));
    wr(mover::RECEIVED, seq);
    for i in 0..4u64 {
        wr(mover::ACK_STAGE + i * 4, if i == 0 { seq } else { 0 });
    }
    publish();
    tt_link(mover::ACK_STAGE, mover::ACK, 16);
    trace(event::ACK_SENT, seq);
}

#[no_mangle]
pub extern "Rust" fn firmware_main() -> ! {
    // NoC #1 when the host asks: base firmware on E0 uses NoC #0 at the same
    // time on Blackhole (`queue::NOC`). Its own coordinate there from the NIU.
    let me = if rd(queue::NOC) != 0 {
        Nic {
            niu: Niu::Noc1,
            me: noc::me(Niu::Noc1),
        }
    } else {
        Nic {
            niu: Niu::Noc0,
            me: (rd(mover::MY_X) as u8, rd(mover::MY_Y) as u8),
        }
    };
    // A count left on this NIU by an earlier image held in reset mid-request
    // would make every wait here wrong: wait for it to drain, or say so.
    drain_or(me, mover::error::NOC_INHERITED);
    let (mut posted, mut received) = (rd(mover::SENT), rd(mover::RECEIVED));
    let mut beat: u32 = 0;
    loop {
        beat = beat.wrapping_add(1);
        wr(mailbox_word(offset::HEARTBEAT), beat);
        wr(queue::PHASE, 0);
        // Nothing written by the NoC or the RX queue invalidates the L0 data
        // cache (MemoryOrdering.md:59), so every poll goes through a fence.
        publish();
        // Every step drains its requests before the loop comes back here, so
        // nothing is in flight: acknowledge, and issue nothing more.
        if rd(queue::QUIESCE) != 0 {
            wr(queue::QUIESCED, 1);
            publish();
            loop {
                beat = beat.wrapping_add(1);
                wr(mailbox_word(offset::HEARTBEAT), beat);
                publish();
            }
        }
        let seq = rd(mover::SEND_SEQ);
        if seq != 0 && seq != posted {
            send(me, seq, &descriptor());
            posted = seq;
        }
        let r = rd(mover::INBOX);
        if r != 0 && r != received && rd(mover::INBOX + 28) == r {
            receive(me, r);
            received = r;
        }
        let ack = rd(mover::ACK);
        if ack != rd(mover::ACKED) {
            trace(event::ACK_SEEN, ack);
            wr(mover::ACKED, ack);
        }
        // Queue mode: the next transfer, once its doorbell has rung and the
        // partner's landing buffer is free (every send acknowledged). Never a
        // blocking wait here, so a receive is never held behind a send.
        let len = rd(queue::LEN);
        if len > queue::MAX {
            fail(mover::error::LENGTH);
        }
        if len != 0 && rd(mover::ACKED) == rd(mover::SENT) {
            let issued = rd(queue::ISSUED);
            let n = issued.wrapping_add(1);
            let limit = rd(queue::LIMIT);
            if (limit == 0 || (limit.wrapping_sub(n) as i32) >= 0)
                && (doorbell(me).wrapping_sub(n) as i32) >= 0
            {
                let seq = rd(mover::SENT).wrapping_add(1).max(1);
                send(me, seq, &entry(issued.wrapping_sub(rd(queue::BASE)) % len));
                wr(queue::ISSUED, n);
                publish();
            }
        }
    }
}
