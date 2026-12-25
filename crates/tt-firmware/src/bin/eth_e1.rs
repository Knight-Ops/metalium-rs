//! The Ethernet-tile image, on RISCV E1: a data mover between chips.
//!
//! Protocol and layout are `tt_isa::eth::mover`, which the host shares. This
//! image is both ends of a link: it sends what the host asks it to, and forwards
//! what its partner sends it. It also keeps the heartbeat, so the host can tell a
//! stuck mover from a dead core.

#![no_std]
#![no_main]

use tt_firmware::{cycles, l1_read32, l1_write32, mailbox_word, noc, publish};
use tt_isa::eth::{self, mover, mover::event, mover::queue, mover::ring};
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
/// (x, y, addr))`, its words ([`queue::piece_words`]) read from `at`.
#[allow(clippy::type_complexity)]
fn piece(at: u64) -> ((u8, u8, u32), u32, u32, (u8, u8, u32)) {
    let (sxy, sa, off, len, dxy, da) = queue::piece_of([
        rd(at + queue::PIECE_XY),
        rd(at + queue::PIECE_SRC_ADDR),
        rd(at + queue::PIECE_DST_ADDR),
        rd(at + queue::PIECE_SPAN),
    ]);
    let xy = |w: u32| ((w & 0xFF) as u8, ((w >> 8) & 0xFF) as u8);
    let ((sx, sy), (dx, dy)) = (xy(sxy), xy(dxy));
    ((sx, sy, sa), off, len, (dx, dy, da))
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
    // The pieces lie after the list's entries ([`queue::PIECES_AT`], set by
    // the host with the list), inside the descriptors' region.
    let base = u64::from(rd(queue::PIECES_AT));
    let len = u64::from(rd(queue::LEN));
    if n == 0
        || base % 16 != 0
        || base < queue::pieces_at(len as u32)
        || base + (u64::from(first) + u64::from(n)) * queue::PIECE_BYTES > queue::DESCRIPTORS_END
        || data % 16 != 0
        || u64::from(data) + table > u64::from(mover::MAX_LEN)
    {
        fail(mover::error::LENGTH);
    }
    let mut in_flight = 0;
    for i in 0..n {
        let at = base + u64::from(first + i) * queue::PIECE_BYTES;
        let (src, off, len, dst) = piece(at);
        check_piece(off, len, data, src.2, dst.2);
        noc_issue(
            me,
            src,
            mover::TX_STAGE + u64::from(off),
            len,
            true,
            &mut in_flight,
        );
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
    let record = [
        seq,
        total,
        queue::VECTORED,
        n,
        data,
        t.signal.0,
        t.signal.1,
        seq,
    ];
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
        noc_issue(
            me,
            dst,
            mover::RX_LAND + u64::from(off),
            len,
            false,
            &mut in_flight,
        );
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
    let record = [
        seq, len, t.dst.0, t.dst.1, t.dst.2, t.signal.0, t.signal.1, seq,
    ];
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

/// A negative control's image: an anomaly taken as the image before the
/// checks took it ([`mover::PROBE_LEGACY_ACCEPT`]). Read on that path only.
#[cold]
fn legacy() -> bool {
    rd(mover::PROBE_LEGACY_ACCEPT) != 0
}

/// A record or acknowledgement out of sequence (`code`): counted
/// ([`queue::ANOMALIES`]) and its `[expected, got]` written over whatever
/// signal anomaly the words held (this one stops E1: it is the last), then this card's
/// waits cancelled -- [`mover::ANOMALY_ABORT`] written once into the
/// `dataflow::ABORT` word of the tile the host named ([`mover::ABORT_TILE`]),
/// if it named one -- and E1 stops with `code` in `ERROR`. Nothing it carried
/// is forwarded or taken.
#[cold]
#[inline(never)]
fn anomaly(me: Nic, code: u32, expected: u32, got: u32) -> ! {
    wr(queue::ANOMALY_PREV, expected);
    wr(queue::ANOMALY_OLD, got);
    wr(queue::ANOMALIES, rd(queue::ANOMALIES).wrapping_add(1));
    let tile = rd(mover::ABORT_TILE);
    if tile & mover::SIGNAL_VALID != 0 {
        let at = tt_isa::dataflow::ABORT as u32;
        let from = mover::ABORT_STAGE as u32 + (at & 15);
        wr(u64::from(from), mover::ANOMALY_ABORT);
        publish();
        let cmd = Command::Write {
            from_local: from,
            to: Endpoint {
                x: (tile & 0xFF) as u8,
                y: ((tile >> 8) & 0xFF) as u8,
                addr: at,
            },
            len: 4,
        };
        issue(me, &cmd, code);
        drain(me);
    }
    fail(code)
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

// ---------------------------------------------------------------------------
// Ring mode (`tt_isa::eth::mover::ring`, `docs/proposals/zero-copy.md` Z1).
// ---------------------------------------------------------------------------

/// Whether TXQ `DATA_QUEUE` would take a command now (BH-55: `CMD` read
/// before `STATUS`). Never waits: the ring's loop does other work meanwhile.
fn txq_free() -> bool {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let _ = rd(q + eth::txq::CMD);
    rd(q + eth::txq::STATUS) & eth::txq::STATUS_CMD_ONGOING == 0
}

/// One TT-link L1 write of at most `TT_LINK_CHUNK` bytes, the queue free.
fn txq_send(src: u64, dst: u64, len: u32) {
    let q = eth::txq_base(eth::DATA_QUEUE);
    let cmd = match eth::TxCommand::L1Write.word(eth::DATA_QUEUE) {
        Some(c) => c,
        None => unreachable!(),
    };
    wr(q + eth::txq::TRANSFER_START_ADDR, src as u32);
    wr(q + eth::txq::TRANSFER_SIZE_BYTES, len);
    wr(q + eth::txq::DEST_ADDR, dst as u32);
    wr(q + eth::txq::CMD, cmd);
    let _ = rd(q + eth::txq::CMD);
}

fn txn(id: u32) -> TxnId {
    match TxnId::new(id as u8) {
        Some(t) => t,
        None => fail(mover::error::RING),
    }
}

/// Issue `cmd` under `id`, after waiting (bounded) for the initiator.
fn issue_as(n: Nic, cmd: &Command, id: TxnId) {
    let ctrl = n.niu.base() + tt_isa::noc::niu::initiator::CMD_CTRL;
    let mut polls = 0u32;
    while rd(ctrl) & 1 != 0 {
        polls += 1;
        if polls > WAIT_POLLS {
            fail(mover::error::NOC_CMD);
        }
    }
    if noc::issue(n.niu, cmd, n.me, id).is_err() {
        fail(mover::error::ALIGNMENT);
    }
}

/// Wait (bounded) for every request under `id`.
fn drain_id(n: Nic, id: TxnId) {
    let mut polls = 0u32;
    loop {
        let left = noc::outstanding(n.niu, id);
        if left == 0 {
            return;
        }
        polls += 1;
        if polls > WAIT_POLLS {
            wr(queue::NOC_STUCK, u32::from(left));
            fail(mover::error::NOC);
        }
    }
}

/// `a` has reached `b`, modulo 2^32.
fn reached(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

/// The ring's geometry, checked: set by the host before E1 starts, read once.
#[derive(Copy, Clone)]
struct Geometry {
    depth: u32,
    slot: u32,
}

fn geometry() -> Geometry {
    let (depth, slot) = (rd(ring::DEPTH), rd(ring::SLOT_BYTES));
    if depth == 0
        || depth > ring::MAX_DEPTH
        || slot == 0
        || slot % 16 != 0
        || slot > ring::SLOT_MAX
        || u64::from(depth) * u64::from(slot) > ring::SLOTS_BYTES
    {
        fail(mover::error::RING);
    }
    Geometry { depth, slot }
}

/// Whether `[at, at + n * size)` lies in the descriptors' region.
fn in_descriptors(at: u32, n: u32, size: u64) -> bool {
    let (at, end) = (u64::from(at), u64::from(at) + u64::from(n) * size);
    at % 16 == 0 && at >= ring::DESCRIPTORS.start && end <= ring::DESCRIPTORS.end
}

/// One side's tables, read while the side is idle (the host loads them only
/// then: `Mover::load_ring`), so a page costs no read of them. `len` zero:
/// the side is off.
#[derive(Copy, Clone, Default)]
struct Tables {
    len: u32,
    base: u32,
    entries: u32,
    pieces: u64,
    pieces_n: u32,
}

/// A side's tables from its words, `LEN` first: the host writes it last.
fn tables(len_at: u64, base_at: u64, entry_at: u64, piece_at: u64, piece_n: u64) -> Tables {
    let len = rd(len_at);
    if len == 0 {
        return Tables::default();
    }
    let (entries, pieces, pieces_n) = (rd(entry_at), rd(piece_at), rd(piece_n));
    if len > ring::MAX_ENTRIES
        || !in_descriptors(entries, len, ring::ENTRY_BYTES)
        || !in_descriptors(pieces, pieces_n, ring::PIECE_BYTES)
    {
        fail(mover::error::RING);
    }
    Tables {
        len,
        base: rd(base_at),
        entries,
        pieces: u64::from(pieces),
        pieces_n,
    }
}

/// Page `page`'s entry: its index and `[first piece, pieces, len, signal
/// word, signal address]`, its pieces checked inside the table.
fn entry_of(t: &Tables, page: u32) -> (u32, [u32; 5]) {
    let i = page.wrapping_sub(t.base) % t.len;
    let at = u64::from(t.entries) + u64::from(i) * ring::ENTRY_BYTES;
    let w = [rd(at), rd(at + 4), rd(at + 8), rd(at + 12), rd(at + 16)];
    if w[1] > ring::MAX_PAGE_PIECES || w[0].checked_add(w[1]).is_none_or(|e| e > t.pieces_n) {
        fail(mover::error::RING);
    }
    (i, w)
}

/// A page's or a piece's bytes in its slot: nonzero whole 16-byte units.
fn check_in_slot(off: u32, len: u32, slot: u32) {
    if len == 0 || len % 16 != 0 || off % 16 != 0 || off.checked_add(len).is_none_or(|e| e > slot) {
        fail(mover::error::RING);
    }
}

/// Note a step: the breadcrumb (no fence: the loop's top publishes), and the
/// trace ring if the pass found tracing on.
fn stamp(tracing: bool, event: u32, seq: u32) {
    wr(queue::PHASE, event);
    if tracing {
        let n = rd(mover::TRACE_COUNT);
        if n < mover::TRACE_EVENTS {
            let at = mover::TRACE_RING + n as u64 * mover::TRACE_RECORD_BYTES;
            wr(at, event);
            wr(at + 4, seq);
            wr(at + 8, cycles());
            wr(at + 12, 0);
            wr(mover::TRACE_COUNT, n + 1);
        }
    }
}

/// The sender's state: its tables and producer, the next page to fill, to
/// send, the partner's pages written out (its acknowledgement), a record
/// owed, the bytes of page `sent` already on the queue, and each slot's
/// page as its fill read it (`[entry, len]`).
struct Tx {
    tables: Tables,
    local_bell: bool,
    /// The producer's `freed` word, `[xy, addr]`.
    freed: [u32; 2],
    fill: u32,
    sent: u32,
    acked: u32,
    record: bool,
    off: u32,
    page: [[u32; 2]; ring::MAX_DEPTH as usize],
    /// The pages and bytes of the batch on the queue (from `sent`).
    batch: u32,
    bytes: u32,
    /// The stamp-free span's marks (`ring::SPAN_FROM`, `SPAN_TO`), and
    /// whether its end is written.
    span: [u32; 2],
    span_ended: bool,
    /// `ring::PROBE_DATA_ONLY`: 1 data only, 2 reads only.
    probe: u32,
}

/// The receiver's state: its tables, records seen, pages landed (their data
/// in L1), write-outs issued, pages done, the last count acknowledged, and
/// each slot's page as its record's check read it (`[first piece, pieces,
/// signal word, signal address]`).
struct Rx {
    tables: Tables,
    landing_wait: bool,
    seen: u32,
    landed: u32,
    issued: u32,
    done: u32,
    ack_sent: u32,
    page: [[u32; 4]; ring::MAX_DEPTH as usize],
}

fn slot_of(base: u64, g: Geometry, page: u32) -> u64 {
    base + u64::from(page % g.depth) * u64::from(g.slot)
}

fn record_of(base: u64, g: Geometry, page: u32) -> u64 {
    base + u64::from(page % g.depth) * ring::RECORD_BYTES
}

/// The sender's tables and producer, re-read while it is idle.
fn tx_refresh(t: &mut Tx) {
    if t.fill != t.acked || t.record || t.off != 0 {
        return;
    }
    t.tables = tables(
        ring::TX_LEN,
        ring::TX_BASE,
        ring::TX_ENTRY_AT,
        ring::TX_PIECE_AT,
        ring::TX_PIECE_N,
    );
    // The rest only once the host has loaded a list: it writes `TX_LEN` last,
    // so with `TX_LEN` zero these words may be half-written (silicon run
    // `1795978440`: a producer pair half-written, read between, `RING`).
    if t.tables.len == 0 {
        return;
    }
    t.local_bell = rd(queue::DOORBELL_X) == mover::NO_TILE;
    t.freed = [rd(ring::TX_FREED_XY), rd(ring::TX_FREED_ADDR)];
    t.probe = rd(ring::PROBE_DATA_ONLY);
    let span = [rd(ring::SPAN_FROM), rd(ring::SPAN_TO)];
    if span != t.span {
        t.span = span;
        t.span_ended = false;
    }
}

/// The sender's fills: take the partner's acknowledgement (freeing slots and,
/// if asked, crediting the producer), then begin every fill whose slot is
/// free and whose doorbell has rung (pulled pages' reads under their own IDs,
/// at most `READ_TXNS` pages ahead of the queue).
fn tx_fill(me: Nic, g: Geometry, t: &mut Tx, tracing: bool) {
    let acked = if t.probe != 0 {
        t.acked
    } else {
        rd(ring::TX_ACKED)
    };
    if acked != t.acked {
        if !t.span_ended && t.span[1] != 0 && reached(acked, t.span[1]) {
            wr(ring::SPAN_END, cycles());
            t.span_ended = true;
        }
        stamp(tracing, event::ACK_SEEN, acked);
        let [xy, addr] = t.freed;
        if xy & 0xFF != mover::NO_TILE {
            let cmd = Command::AtomicIncrement {
                to: Endpoint {
                    x: (xy & 0xFF) as u8,
                    y: ((xy >> 8) & 0xFF) as u8,
                    addr,
                },
                value: acked.wrapping_sub(t.acked),
                ret_local: queue::ATOMIC_RETURN as u32,
            };
            issue(me, &cmd, mover::error::SIGNAL);
            drain(me);
        }
        t.acked = acked;
    }
    tx_refresh(t);
    if t.tables.len == 0 {
        return;
    }
    let mut ready: Option<u32> = None;
    let start = t.fill;
    loop {
        let f = t.fill;
        // Its slot free (TX and the partner's RX alike), and no more pages
        // read ahead than IDs to tell them apart.
        if f.wrapping_sub(t.acked) >= g.depth || f.wrapping_sub(t.sent) >= ring::READ_TXNS {
            break;
        }
        let bell = match ready {
            Some(r) => r,
            None => {
                let r = if t.local_bell {
                    rd(ring::READY)
                } else {
                    doorbell(me)
                };
                ready = Some(r);
                r
            }
        };
        if !reached(bell, f.wrapping_add(1)) {
            break;
        }
        let (i, e) = entry_of(&t.tables, f);
        check_in_slot(0, e[2], g.slot);
        if f.wrapping_add(1) == t.span[0] {
            wr(ring::SPAN_START, cycles());
        }
        stamp(tracing, event::SEND_PICKUP, f.wrapping_add(1));
        t.page[(f % g.depth) as usize] = [i, e[2]];
        let slot = slot_of(ring::TX_SLOTS, g, f);
        let id = txn(u32::from(ring::READ_TXN_BASE) + f % ring::READ_TXNS);
        for p in 0..e[1] {
            let at = t.tables.pieces + u64::from(e[0] + p) * ring::PIECE_BYTES;
            let (xy, addr, off, plen) = (rd(at), rd(at + 4), rd(at + 8), rd(at + 12));
            check_in_slot(off, plen, e[2]);
            if addr % 16 != 0 {
                fail(mover::error::ALIGNMENT);
            }
            let mut done = 0;
            while done < plen {
                let n = (plen - done).min(MAX_REQUEST_BYTES);
                let cmd = Command::Read {
                    from: Endpoint {
                        x: (xy & 0xFF) as u8,
                        y: ((xy >> 8) & 0xFF) as u8,
                        addr: addr + done,
                    },
                    to_local: (slot + u64::from(off + done)) as u32,
                    len: n,
                };
                issue_as(me, &cmd, id);
                done += n;
            }
        }
        t.fill = f.wrapping_add(1);
    }
    if t.fill != start {
        wr(ring::TX_FILLED, t.fill);
    }
}

/// The sender's next command on the queue, if it has one: a record owed,
/// else the next chunk of the next filled page (its reads landed), whose
/// last chunk stages its record.
fn tx_send(me: Nic, g: Geometry, t: &mut Tx, tracing: bool) -> bool {
    let s = t.sent;
    if t.record {
        txq_send(
            record_of(ring::TX_RECORDS, g, s),
            record_of(ring::RX_RECORDS, g, s),
            ring::RECORD_BYTES as u32,
        );
        t.record = false;
        t.sent = s.wrapping_add(t.batch);
        wr(ring::TX_SENT, t.sent);
        stamp(tracing, event::RECORD_SENT, t.sent);
        return true;
    }
    if s == t.fill {
        return false;
    }
    if t.off == 0 {
        // A batch: the filled pages from `s` whose reads have landed (a
        // pushed page's slot is the producer's to fill, its own wait on its
        // `freed` word), in contiguous slots (no wrap), every one but the
        // last whole: one data range and one record for all of them.
        // At most half the ring (its acknowledgement then overlaps the other
        // half's sending) and one TT-link command (a page past one goes
        // alone): a batch of the whole ring stalled each lap for the ack's
        // round trip (stage 1 at `69e1955`: 32 KiB x 4 fell 37.5 -> 28 GB/s).
        let room = (g.depth - s % g.depth).min((g.depth / 2).max(1));
        let (mut n, mut bytes) = (0u32, 0u32);
        while n < room && s.wrapping_add(n) != t.fill {
            let k = s.wrapping_add(n);
            let id = txn(u32::from(ring::READ_TXN_BASE) + k % ring::READ_TXNS);
            if noc::outstanding(me.niu, id) != 0 {
                break;
            }
            let len = t.page[(k % g.depth) as usize][1];
            if n > 0 && n * g.slot + len > mover::TT_LINK_CHUNK {
                break;
            }
            n += 1;
            bytes = (n - 1) * g.slot + len;
            if len != g.slot {
                break;
            }
        }
        if n == 0 {
            return false;
        }
        t.batch = n;
        t.bytes = bytes;
        stamp(tracing, event::NOC_IN_DONE, s.wrapping_add(n));
        if t.probe == 2 {
            // The read probe: the pages' reads have landed; nothing is sent.
            t.sent = s.wrapping_add(n);
            t.acked = t.sent;
            wr(ring::TX_SENT, t.sent);
            if !t.span_ended && t.span[1] != 0 && reached(t.sent, t.span[1]) {
                wr(ring::SPAN_END, cycles());
                t.span_ended = true;
            }
            return true;
        }
    }
    let rx = slot_of(ring::RX_SLOTS, g, s);
    let chunk = (t.bytes - t.off).min(mover::TT_LINK_CHUNK);
    txq_send(
        slot_of(ring::TX_SLOTS, g, s) + u64::from(t.off),
        rx + u64::from(t.off),
        chunk,
    );
    t.off += chunk;
    if t.off < t.bytes {
        return true;
    }
    t.off = 0;
    let n = t.batch;
    let last = s.wrapping_add(n - 1);
    let [i, _] = t.page[(s % g.depth) as usize];
    let len = t.page[(last % g.depth) as usize][1];
    stamp(tracing, event::DATA_SENT, s.wrapping_add(n));
    if t.probe != 0 {
        // The probe: no record, the slots free at once.
        t.sent = s.wrapping_add(n);
        t.acked = t.sent;
        wr(ring::TX_SENT, t.sent);
        if !t.span_ended && t.span[1] != 0 && reached(t.sent, t.span[1]) {
            wr(ring::SPAN_END, cycles());
            t.span_ended = true;
        }
        return true;
    }
    // The slot's record stage: its last record (a batch from page s - depth
    // or earlier) arrived, as the slot's acknowledgement says.
    let at = record_of(ring::TX_RECORDS, g, s);
    let seq = s.wrapping_add(1);
    for (k, v) in [seq, len, i, rx as u32, n, 0, 0, seq].iter().enumerate() {
        wr(at + k as u64 * 4, *v);
    }
    // In L1 before the queue reads it.
    publish();
    t.record = true;
    true
}

/// The receiver's tables, re-read while it is idle.
fn rx_refresh(r: &mut Rx) {
    if r.seen != r.done || r.ack_sent != r.done {
        return;
    }
    r.tables = tables(
        ring::RX_LEN,
        ring::RX_BASE,
        ring::RX_ENTRY_AT,
        ring::RX_PIECE_AT,
        ring::RX_PIECE_N,
    );
    r.landing_wait = rd(mover::LANDING_WAIT) != 0;
}

/// The receiver's step: records seen in order (each checked against the
/// slot and entry it should name, its entry read once), the landing
/// watermark, write-outs issued under each slot's ID, and pages completed in
/// order (signals after).
fn rx_step(me: Nic, g: Geometry, r: &mut Rx, tracing: bool) {
    rx_refresh(r);
    if r.tables.len == 0 {
        return;
    }
    loop {
        let at = record_of(ring::RX_RECORDS, g, r.seen);
        let (w0, w7) = (rd(at), rd(at + 28));
        let seq = r.seen.wrapping_add(1);
        if w0 != w7 || w0 != seq {
            // A whole record from a later page than this one is out of
            // order; an earlier one (the slot's last batch, or none) waits.
            if w0 == w7 && w0 != 0 && (w0.wrapping_sub(seq) as i32) > 0 {
                fail(mover::error::RING_ORDER);
            }
            break;
        }
        let (i, _) = entry_of(&r.tables, r.seen);
        if rd(at + 8) != i || u64::from(rd(at + 12)) != slot_of(ring::RX_SLOTS, g, r.seen) {
            fail(mover::error::RING_ORDER);
        }
        let n = rd(at + 16);
        if n == 0 || n > g.depth - r.seen % g.depth {
            fail(mover::error::RING);
        }
        check_in_slot(0, rd(at + 4), g.slot);
        for k in 0..n {
            let page = r.seen.wrapping_add(k);
            let (_, e) = entry_of(&r.tables, page);
            r.page[(page % g.depth) as usize] = [e[0], e[1], e[3], e[4]];
        }
        r.seen = r.seen.wrapping_add(n);
        stamp(tracing, event::RECORD_SEEN, r.seen);
        wr(ring::RX_SEEN, r.seen);
    }
    // Everything accepted before the records just seen is in L1 once the RX
    // queue has no write outstanding (`mover::LANDING_WAIT`).
    if r.landed != r.seen {
        let committed = !r.landing_wait
            || rd(eth::rxq_base(eth::DATA_QUEUE) + eth::rxq::OUTSTANDING_WR_CNT) == 0;
        if committed {
            r.landed = r.seen;
            stamp(tracing, event::LANDED, r.landed);
        } else {
            wr(
                ring::RX_LAND_STALLS,
                rd(ring::RX_LAND_STALLS).wrapping_add(1),
            );
        }
    }
    while r.issued != r.landed && r.issued.wrapping_sub(r.done) < ring::MAX_DEPTH {
        let [first, pieces, _, _] = r.page[(r.issued % g.depth) as usize];
        let slot = slot_of(ring::RX_SLOTS, g, r.issued);
        let id = txn(u32::from(ring::WRITE_TXN_BASE) + r.issued % ring::WRITE_TXNS);
        for p in 0..pieces {
            let at = r.tables.pieces + u64::from(first + p) * ring::PIECE_BYTES;
            let (off, plen, xy, addr) = (rd(at), rd(at + 4), rd(at + 8), rd(at + 12));
            check_in_slot(off, plen, g.slot);
            if addr % 16 != 0 {
                fail(mover::error::ALIGNMENT);
            }
            let mut done = 0;
            while done < plen {
                let n = (plen - done).min(MAX_REQUEST_BYTES);
                let cmd = Command::Write {
                    from_local: (slot + u64::from(off + done)) as u32,
                    to: Endpoint {
                        x: (xy & 0xFF) as u8,
                        y: ((xy >> 8) & 0xFF) as u8,
                        addr: addr + done,
                    },
                    len: n,
                };
                issue_as(me, &cmd, id);
                done += n;
            }
        }
        r.issued = r.issued.wrapping_add(1);
    }
    let start = r.done;
    while r.done != r.issued {
        let id = txn(u32::from(ring::WRITE_TXN_BASE) + r.done % ring::WRITE_TXNS);
        if noc::outstanding(me.niu, id) != 0 {
            break;
        }
        let [_, _, word, addr] = r.page[(r.done % g.depth) as usize];
        r.done = r.done.wrapping_add(1);
        stamp(tracing, event::NOC_OUT_DONE, r.done);
        // After its writes (and every earlier page's) are acknowledged.
        signal(me, word, addr);
    }
    if r.done != start {
        wr(ring::RX_DONE, r.done);
    }
}

/// The receiver's acknowledgement, if it owes one: its pages done.
fn rx_ack(r: &mut Rx, tracing: bool) -> bool {
    if r.ack_sent == r.done {
        return false;
    }
    wr(ring::ACK_STAGE, r.done);
    publish();
    txq_send(ring::ACK_STAGE, ring::TX_ACKED, 16);
    r.ack_sent = r.done;
    stamp(tracing, event::ACK_SENT, r.done);
    true
}

/// Wait (bounded) for every ring request and the queue: nothing in flight.
fn ring_quiesce(me: Nic) {
    for id in u32::from(ring::WRITE_TXN_BASE)..u32::from(ring::READ_TXN_BASE) + ring::READ_TXNS {
        drain_id(me, txn(id));
    }
    txq_idle();
}

/// Queue commands a loop pass at most: the queue latches one at a time, so
/// a pass that finds it free gives it what is owed (a record, an
/// acknowledgement, the next chunk) until it is busy (the meter, run
/// `1795972756`: one command a pass held a page to ~3 passes, ~1 us).
const COMMANDS_A_PASS: u32 = 4;

fn ring_main(me: Nic) -> ! {
    let g = geometry();
    let sent = rd(ring::TX_SENT);
    let mut t = Tx {
        tables: Tables::default(),
        local_bell: true,
        freed: [mover::NO_TILE, 0],
        // A fill begun but not sent by an earlier start is begun again.
        fill: sent,
        sent,
        acked: rd(ring::TX_ACKED),
        record: false,
        off: 0,
        page: [[0; 2]; ring::MAX_DEPTH as usize],
        batch: 0,
        bytes: 0,
        span: [0, 0],
        span_ended: true,
        probe: 0,
    };
    let done = rd(ring::RX_DONE);
    let mut r = Rx {
        tables: Tables::default(),
        landing_wait: true,
        seen: done,
        landed: done,
        issued: done,
        done,
        ack_sent: done,
        page: [[0; 4]; ring::MAX_DEPTH as usize],
    };
    let mut beat: u32 = 0;
    loop {
        beat = beat.wrapping_add(1);
        wr(mailbox_word(offset::HEARTBEAT), beat);
        wr(queue::PHASE, 0);
        // Every poll below goes through a fence (MemoryOrdering.md:59).
        publish();
        if rd(queue::QUIESCE) != 0 {
            ring_quiesce(me);
            wr(queue::QUIESCED, 1);
            publish();
            loop {
                beat = beat.wrapping_add(1);
                wr(mailbox_word(offset::HEARTBEAT), beat);
                publish();
            }
        }
        let tracing = rd(mover::TRACE) != 0;
        tx_fill(me, g, &mut t, tracing);
        rx_step(me, g, &mut r, tracing);
        // The sender's record first (it frees the receiver), then an
        // acknowledgement owed, then the next data.
        let mut busy = false;
        for _ in 0..COMMANDS_A_PASS {
            if !txq_free() {
                busy = true;
                break;
            }
            let gave = (t.record && tx_send(me, g, &mut t, tracing))
                || rx_ack(&mut r, tracing)
                || tx_send(me, g, &mut t, tracing);
            if !gave {
                break;
            }
        }
        if busy && (t.record || t.sent != t.fill || r.ack_sent != r.done) {
            wr(ring::TX_QUEUE_BUSY, rd(ring::TX_QUEUE_BUSY).wrapping_add(1));
        }
    }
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
    if rd(ring::MODE) != 0 {
        ring_main(me);
    }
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
        // A whole record (words 0 and 7 agree; a half-written one is not
        // looked at): empty, idle (the last, again), the next, or an anomaly.
        let r = rd(mover::INBOX);
        if r != 0 && r != received && rd(mover::INBOX + 28) == r {
            if r != mover::next_seq(received) && !legacy() {
                anomaly(me, mover::error::RECORD_SEQ, mover::next_seq(received), r);
            }
            receive(me, r);
            received = r;
        }
        // An acknowledgement: empty, idle (the last), the send outstanding,
        // or an anomaly.
        let ack = rd(mover::ACK);
        if ack != 0 && ack != rd(mover::ACKED) {
            let sent = rd(mover::SENT);
            if ack != sent && !legacy() {
                anomaly(me, mover::error::ACK_SEQ, sent, ack);
            }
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
