//! The firmware's replies to the host's protocol words, each a few lines.
//!
//! A rule fires on a host write that covers a watched word ([`watched`]) and writes what the
//! firmware would have written by the time the host next looks. Nothing runs: a list "finishes"
//! the moment it is queued, a role acknowledges the generation it was given, the ARC answers at
//! once. That is all the host's control flow needs, so the host builds exactly the programs,
//! lists and traces it would for a card.
//!
//! The Tensix rules ([`on_tensix_write`]):
//!
//! - **Reset release.** Releasing RISCV B or NC from reset (`SOFT_RESET_0`) starts its mover:
//!   its `STATUS` reads `RUNNING` and its `CAPS` `VALID` (`DataMover::start_on`). Releasing a
//!   role core (T0, T1, T2) runs its image: with a non-zero `GENERATION` the resident runner
//!   acknowledges it (`ACK = GENERATION`, `Resident::start`); with zero it runs once
//!   (`STATUS = DONE`, `runtime::run`).
//! - **Role generation.** A role's `GENERATION` written while its core runs is acknowledged
//!   (`ACK = GENERATION`: `Resident::wait`).
//! - **Single descriptor.** A mover's `SEQ` written while it runs finishes it:
//!   `DONE = SEQ`, `ERROR = NONE` (`DataMover::wait`).
//! - **Queue.** A mover's `QUEUE_HEAD` written while it runs finishes every list up to it:
//!   `QUEUE_DONE = QUEUE_HEAD`, `QUEUE_ERROR = NONE`; `TRACE_PROGRESS` counts the lists
//!   (`DataMover::refresh`, `wait_for`). The lists it finished have run: each `CREDIT` entry in
//!   them adds its value to its word, on this tile, another, or an Ethernet tile's ring
//!   (`tt_kernels::channel`, the mesh's doorbells).
//!
//! The ARC's ([`arc`]) and the Ethernet tiles' ([`eth`]) are in their modules.

use std::collections::HashMap;

use tt_isa::dm::{self, Mover};
use tt_isa::mailbox::{self, role::Mailbox, status};
use tt_isa::tensix::{self, Core};

use crate::transport::Sparse;

pub mod arc;
pub mod eth;

/// What a write's rules did, for the transport's counters, or why the write is refused.
#[derive(Default)]
pub(crate) struct Effects {
    pub lists: u64,
    pub descriptors: u64,
    pub arc_messages: u64,
    pub generations: u64,
    pub credits: u64,
    /// The write asks for something the dummy will not pretend to do.
    pub refused: Option<String>,
}

/// The cores a `SOFT_RESET_0` word holds.
const BABIES: [Core; 5] = [Core::B, Core::T0, Core::T1, Core::T2, Core::NC];

/// Does a write of `len` bytes at `addr` on `tile` touch a word some rule watches? Cheap: the
/// bulk of the host's writes (programs, lists, data) touch none.
pub(crate) fn watched(tile: (u8, u8), addr: u64, len: usize) -> bool {
    let end = addr + len as u64;
    if (tile.0, tile.1) == (tt_isa::arc::ARC_X, tt_isa::arc::ARC_Y) {
        return arc::watched(addr, end);
    }
    if eth::is_eth_tile(tile) {
        return eth::watched(addr, end);
    }
    let hits = |lo: u64, hi: u64| addr < hi && end > lo;
    hits(tensix::SOFT_RESET_0, tensix::SOFT_RESET_0 + 4)
        || hits(
            mailbox::role::BASE,
            mailbox::role::BASE + 3 * mailbox::role::STRIDE,
        )
        || hits(Mover::B.mailbox, Mover::B.mailbox + 0x100)
        || hits(Mover::NC.mailbox, Mover::NC.mailbox + 0x100)
}

/// Apply the rules a write of `src` at `addr` (which held `before`) fires on `tile`.
pub(crate) fn on_write(
    tile: (u8, u8),
    addr: u64,
    before: &[u8],
    src: &[u8],
    tiles: &mut HashMap<(u8, u8), Sparse>,
    eth_mask: u32,
    fx: &mut Effects,
) -> Result<(), tt_device::TransportError> {
    if (tile.0, tile.1) == (tt_isa::arc::ARC_X, tt_isa::arc::ARC_Y) {
        let m = tiles.entry(tile).or_default();
        arc::on_write(m, addr, src, fx);
        return Ok(());
    }
    if eth::is_eth_tile(tile) {
        let m = tiles.entry(tile).or_default();
        let old = before
            .get(..4)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
        eth::on_write(m, old, addr, src, fx);
        return Ok(());
    }
    let m = tiles.entry(tile).or_default();
    // Each aligned dword the write covers, old and new.
    let first = addr & !3;
    let mut at = first;
    let mut credits = Vec::new();
    while at < addr + src.len() as u64 {
        let word = |bytes: &[u8]| -> Option<u32> {
            let lo = at.checked_sub(addr)? as usize;
            bytes
                .get(lo..lo + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        };
        if let (Some(old), Some(new)) = (word(before), word(src)) {
            on_tensix_write(m, at, old, new, fx);
            for mover in [Mover::B, Mover::NC] {
                if at == mover.at(dm::QUEUE_HEAD) && running(m, mover.core) {
                    credits.extend(queued_credits(m, mover, old, new));
                }
            }
        }
        at += 4;
    }
    // A finished list's credits have landed: each adds its value to its word.
    for (x, y, addr, value) in credits {
        let target = eth::raw_of(eth_mask, (x, y)).unwrap_or((x, y));
        let t = tiles.entry(target).or_default();
        t.w32(addr, t.r32(addr).wrapping_add(value));
        fx.credits += 1;
    }
    Ok(())
}

/// The `CREDIT` entries of the lists a mover's queue head moved over, `old` to `new`: each
/// `(x, y, address, value)`. Records are stepped over whole; a packet's sections are inline, so
/// their credits are seen too (`dm::op::PAIR`).
fn queued_credits(m: &Sparse, mover: Mover, old: u32, new: u32) -> Vec<(u8, u8, u64, u32)> {
    let mut out = Vec::new();
    let mut h = old;
    while h != new {
        let slot = m.r32(mover.at(dm::QUEUE_SLOTS) + u64::from(h % dm::QUEUE_LEN) * 4);
        let (first, n) = (slot & 0xFFFF, slot >> 16);
        let mut i = 0;
        while i < n {
            let at = mover.list + u64::from((first + i) % dm::LIST_MAX) * dm::ENTRY_BYTES;
            let op = m.r32(at);
            if op == dm::op::CREDIT {
                let w = |k: u64| m.r32(at + 4 * k);
                out.push((w(1) as u8, w(2) as u8, u64::from(w(3)), w(4)));
            }
            i += dm::record::len(op).max(1) as u32;
        }
        h = h.wrapping_add(1);
    }
    out
}

fn running(m: &Sparse, core: Core) -> bool {
    m.r32(tensix::SOFT_RESET_0) & core.soft_reset_mask() == 0
}

fn thread_of(core: Core) -> Option<u32> {
    match core {
        Core::T0 => Some(0),
        Core::T1 => Some(1),
        Core::T2 => Some(2),
        _ => None,
    }
}

fn mover_of(core: Core) -> Option<Mover> {
    match core {
        Core::B => Some(Mover::B),
        Core::NC => Some(Mover::NC),
        _ => None,
    }
}

/// A role runs its image: one run (`DONE`), or the resident runner's acknowledgement.
fn role_runs(m: &mut Sparse, thread: u32, fx: &mut Effects) {
    let mb = Mailbox::of(thread);
    let generation = m.r32(mb.generation());
    if generation != 0 {
        m.w32(mb.ack(), generation);
        fx.generations += 1;
    }
    m.w32(mb.status(), status::DONE);
}

fn on_tensix_write(m: &mut Sparse, at: u64, old: u32, new: u32, fx: &mut Effects) {
    if at == tensix::SOFT_RESET_0 {
        for core in BABIES {
            let mask = core.soft_reset_mask();
            if old & mask != 0 && new & mask == 0 {
                if let Some(mover) = mover_of(core) {
                    m.w32(mover.mailbox + mailbox::offset::STATUS, status::RUNNING);
                    m.w32(mover.at(dm::CAPS), dm::caps::VALID);
                }
                if let Some(thread) = thread_of(core) {
                    role_runs(m, thread, fx);
                }
            }
        }
        return;
    }
    for thread in 0..3u32 {
        let mb = Mailbox::of(thread);
        if at == mb.generation()
            && new != 0
            && running(m, [Core::T0, Core::T1, Core::T2][thread as usize])
        {
            m.w32(mb.ack(), new);
            fx.generations += 1;
            return;
        }
    }
    for mover in [Mover::B, Mover::NC] {
        if !running(m, mover.core) {
            continue;
        }
        if at == mover.at(dm::SEQ) && new != 0 {
            m.w32(mover.at(dm::ERROR), dm::error::NONE);
            m.w32(mover.at(dm::DONE), new);
            fx.descriptors += 1;
        } else if at == mover.at(dm::QUEUE_HEAD) {
            m.w32(mover.at(dm::QUEUE_ERROR), dm::error::NONE);
            m.w32(mover.at(dm::QUEUE_DONE), new);
            let progress = m.r32(mover.at(dm::TRACE_PROGRESS));
            m.w32(
                mover.at(dm::TRACE_PROGRESS),
                progress.wrapping_add(new.wrapping_sub(old)),
            );
            fx.lists += u64::from(new.wrapping_sub(old));
        }
    }
}

/// A name for the word at `addr` on `tile`, for a failure message.
pub fn describe(tile: (u8, u8), addr: u64) -> String {
    if (tile.0, tile.1) == (tt_isa::arc::ARC_X, tt_isa::arc::ARC_Y) {
        return format!("the ARC's word {addr:#x}");
    }
    if eth::is_eth_tile(tile) {
        return eth::describe(addr);
    }
    if addr == tensix::SOFT_RESET_0 {
        return "SOFT_RESET_0".into();
    }
    for thread in 0..3u32 {
        let mb = Mailbox::of(thread);
        let base = mb.base();
        if (base..base + mailbox::role::STRIDE).contains(&addr) {
            let names = [
                (mb.status(), "STATUS"),
                (mb.panic_code(), "PANIC_CODE"),
                (mb.generation(), "GENERATION"),
                (mb.ack(), "ACK"),
                (mb.program_len(), "PROGRAM_LEN"),
                (mb.program_addr(), "PROGRAM_ADDR"),
            ];
            let name = names
                .iter()
                .find(|(a, _)| *a == addr)
                .map_or_else(|| format!("+{:#x}", addr - base), |(_, n)| n.to_string());
            return format!("role {thread}'s mailbox word {name}");
        }
    }
    for (who, mover) in [("B", Mover::B), ("NC", Mover::NC)] {
        if (mover.mailbox..mover.mailbox + 0x400).contains(&addr) {
            let names = [
                (dm::SEQ, "SEQ"),
                (dm::DONE, "DONE"),
                (dm::ERROR, "ERROR"),
                (dm::CAPS, "CAPS"),
                (dm::QUEUE_HEAD, "QUEUE_HEAD"),
                (dm::QUEUE_DONE, "QUEUE_DONE"),
                (dm::QUEUE_ERROR, "QUEUE_ERROR"),
                (dm::TRACE_PROGRESS, "TRACE_PROGRESS"),
                (dm::BARRIER_RELEASE, "BARRIER_RELEASE"),
                (dm::SPLIT_EARLY, "SPLIT_EARLY"),
            ];
            let name = if addr == mover.mailbox + mailbox::offset::STATUS {
                "STATUS".to_string()
            } else {
                names
                    .iter()
                    .find(|(b, _)| mover.at(*b) == addr)
                    .map_or_else(
                        || format!("+{:#x}", addr - mover.mailbox),
                        |(_, n)| n.to_string(),
                    )
            };
            return format!("mover {who}'s word {name}");
        }
    }
    format!("Tensix word {addr:#x}")
}
