//! The ARC: its telemetry table from the fixture, and its application message queue.
//!
//! The table is laid out as `TelemetryTable::read` walks it: `TELEMETRY_PTR` names a header
//! (version, entry count, then each entry's tag and data offset), `TELEMETRY_DATA` the data
//! words. The queue is UMD's (`Device::arc_message`): a request written at the request write
//! pointer and `FW_INT` raised is answered at once, the response ring advanced. `AICLK_GO_BUSY`
//! and `AICLK_GO_LONG_IDLE` move the AICLK tag between the fixture's operating points (the host
//! waits for it to settle); any other message is answered with a failing status, naming it.

use tt_isa::arc::{self, msg, queue, tag};

use super::ARC;
use crate::fixture::Card;
use crate::transport::{Counters, Sparse, Tiles};

const HEADER: u64 = arc::CSM_BASE + 0x1000;
const DATA: u64 = arc::CSM_BASE + 0x2000;
const CONTROL: u64 = arc::CSM_BASE + 0x3000;
const QUEUES: u64 = arc::CSM_BASE + 0x4000;
/// Entries in each queue's ring.
const ENTRIES: u64 = 4;
/// A response's status for a message the dummy does not answer (>= `RESPONSE_OK_LIMIT`).
const UNANSWERED: u32 = 0xFE;

fn queue_base() -> u64 {
    let bytes = (queue::HEADER_WORDS + 2 * ENTRIES * queue::ENTRY_WORDS) * 4;
    QUEUES + queue::APPLICATION * bytes
}

/// The data word of `tag`, if the table has it: entries in ascending tag order, one word each.
fn data_word(card: &Card, t: u16) -> Option<u64> {
    card.tags
        .keys()
        .position(|&k| k == t)
        .map(|i| DATA + 4 * i as u64)
}

/// Lay the ARC's table and queue out in its tile's memory.
pub(crate) fn install(card: &Card, tiles: &mut Tiles) {
    let m = tiles.entry(ARC).or_default();
    m.w32(arc::TELEMETRY_PTR, HEADER as u32);
    m.w32(arc::TELEMETRY_DATA, DATA as u32);
    m.w32(HEADER, 1 << 16);
    m.w32(HEADER + 4, card.tags.len() as u32);
    for (i, (&t, &v)) in card.tags.iter().enumerate() {
        m.w32(HEADER + 8 + 4 * i as u64, u32::from(t) | ((i as u32) << 16));
        m.w32(DATA + 4 * i as u64, v);
    }
    m.w32(queue::CONTROL_PTR, CONTROL as u32);
    m.w32(CONTROL, QUEUES as u32);
    m.w32(CONTROL + 4, ENTRIES as u32);
    // Where the busy/idle messages move the clock: the fixture's points, kept in two spare CSM
    // words so the rule needs no state of its own.
    m.w32(CONTROL + 8, card.aiclk_busy);
    m.w32(CONTROL + 12, card.aiclk_idle);
    m.w32(
        CONTROL + 16,
        data_word(card, tag::AICLK).unwrap_or(0) as u32,
    );
}

pub(crate) fn watched(addr: u64, end: u64) -> bool {
    addr < queue::FW_INT + 4 && end > queue::FW_INT
}

/// `FW_INT` raised: answer every request waiting in the application queue. The error names the last
/// message among them that the dummy does not answer, which got a failing status.
pub(crate) fn on_write(
    m: &mut Sparse,
    addr: u64,
    src: &[u8],
    counters: &mut Counters,
) -> Result<(), String> {
    if addr != queue::FW_INT || src.len() != 4 {
        return Ok(());
    }
    let mut answered = Ok(());
    let base = queue_base();
    let word = |i: u64| base + i * 4;
    let wrap = 2 * ENTRIES;
    loop {
        let (wptr, rptr) = (
            u64::from(m.r32(word(queue::REQUEST_WPTR))),
            u64::from(m.r32(word(queue::REQUEST_RPTR))),
        );
        if wptr == rptr {
            return answered;
        }
        let slot = queue::HEADER_WORDS + (rptr % ENTRIES) * queue::ENTRY_WORDS;
        let code = m.r32(word(slot));
        let mut response = [0u32; 8];
        let aiclk = u64::from(m.r32(CONTROL + 16));
        match code {
            msg::AICLK_GO_BUSY if aiclk != 0 => m.w32(aiclk, m.r32(CONTROL + 8)),
            msg::AICLK_GO_LONG_IDLE if aiclk != 0 => m.w32(aiclk, m.r32(CONTROL + 12)),
            _ => {
                response[0] = UNANSWERED;
                answered = Err(format!(
                    "the ARC got message {code:#x}, which the dummy does not answer"
                ));
            }
        }
        let resp = u64::from(m.r32(word(queue::RESPONSE_WPTR)));
        let rslot = queue::HEADER_WORDS + (ENTRIES + resp % ENTRIES) * queue::ENTRY_WORDS;
        for (i, w) in response.iter().enumerate() {
            m.w32(word(rslot + i as u64), *w);
        }
        m.w32(word(queue::RESPONSE_WPTR), ((resp + 1) % wrap) as u32);
        m.w32(word(queue::REQUEST_RPTR), ((rptr + 1) % wrap) as u32);
        counters.arc_messages += 1;
    }
}
