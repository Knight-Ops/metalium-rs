//! The Ethernet tiles: their base firmware's link state, from the fixture's cables, and E1's
//! replies.
//!
//! Base firmware's `BOOT_RESULTS` (`Device::eth_link_state`): every enabled endpoint publishes
//! its own MAC; a cabled one is Up and has exchanged MACs with its partner, so
//! `tt_kernels::link::discover` pairs exactly the fixture's cables, in its own order. An
//! uncabled one is Down.
//!
//! E1 (the `eth_e1` mover, `tt_kernels::link::Mover`):
//!
//! - **Reset release.** Releasing E1 (`SOFT_RESET_0`'s E1 bit) starts its image: its mailbox
//!   `STATUS` reads `RUNNING` (`start_end`).
//! - **Quiesce.** `QUIESCE` written while E1 runs is acknowledged: `QUIESCED = 1`
//!   (`park_quiesced`).
//! - **Send.** `SEND_SEQ` written while E1 runs is sent and acknowledged: `SENT = ACKED = SEND_SEQ`,
//!   `ERROR = 0` (`Mover::wait`).
//! - **Delivery.** A staged send to the landing buffer (the link proof's, `Mesh::new`) reaches the
//!   cable's other end over [`Wires`]: its payload lands at `RX_LAND` and `RECEIVED = SEND_SEQ`
//!   once that end's E1 runs. Any other send moves no bytes, but `RECEIVED` counts it.
//! - **Queue.** `ISSUED` reads as far as the loaded list's doorbell reaches ([`derived`]): every
//!   transfer rung is sent at once (`Mesh::settle`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use tt_isa::eth::{self, boot, mover, EthCore, ENDPOINT_X};
use tt_isa::mailbox::{offset, status};
use tt_isa::noc::grid;

use super::Effects;
use crate::fixture::{Cable, Card};
use crate::transport::Sparse;

/// Is `tile` an Ethernet tile: raw row 1 at an endpoint's X, or translated row 25?
pub(crate) fn is_eth_tile(tile: (u8, u8)) -> bool {
    (tile.1 == grid::ETHERNET_ROW && ENDPOINT_X.contains(&tile.0))
        || (tile.1 == grid::ETHERNET_TRANSLATED_ROW
            && grid::ETHERNET_TRANSLATED_X.contains(&tile.0))
}

/// The MAC words `(hi, lo)` of endpoint `ep` on `card` (`Mac::from_words`).
fn mac(card: u16, ep: u8) -> (u32, u32) {
    (0x20_0000 | u32::from(card), 0x10_0000 | u32::from(ep))
}

/// Publish every enabled endpoint's link state.
pub(crate) fn install(card: &Card, cables: &[Cable], tiles: &mut HashMap<(u8, u8), Sparse>) {
    let enabled = card
        .tags
        .get(&tt_isa::arc::tag::ENABLED_ETH)
        .copied()
        .unwrap_or(0);
    for (ep, &x) in ENDPOINT_X.iter().enumerate() {
        let ep = ep as u8;
        if enabled & (1 << ep) == 0 {
            continue;
        }
        let m = tiles.entry((x, grid::ETHERNET_ROW)).or_default();
        let w = |i: u64| eth::BOOT_RESULTS + 4 * i;
        // E0 runs base firmware; E1 is held until the host starts it.
        m.w32(eth::SOFT_RESET_0, EthCore::E1.soft_reset_bit());
        let (hi, lo) = mac(card.card, ep);
        m.w32(w(boot::OWN_INFO + boot::INFO_MAC), hi);
        m.w32(w(boot::OWN_INFO + boot::INFO_MAC + 1), lo);
        match peer(cables, (card.card, ep)) {
            Some((pc, pep)) => {
                m.w32(w(boot::PORT_STATUS), 1);
                let (hi, lo) = mac(pc, pep);
                m.w32(w(boot::INFO_EXCHANGE), boot::EXCHANGED);
                m.w32(w(boot::PEER_INFO + boot::INFO_MAC), hi);
                m.w32(w(boot::PEER_INFO + boot::INFO_MAC + 1), lo);
            }
            None => m.w32(w(boot::PORT_STATUS), 2),
        }
    }
}

pub(crate) fn watched(addr: u64, end: u64) -> bool {
    let hits = |lo: u64, hi: u64| addr < hi && end > lo;
    hits(eth::SOFT_RESET_0, eth::SOFT_RESET_0 + 4)
        || hits(mover::SEND_SEQ, mover::SEND_SEQ + 4)
        || hits(mover::queue::QUIESCE, mover::queue::QUIESCE + 4)
}

/// One Ethernet endpoint of one card.
type End = (u16, u8);

/// A send on its way: its number, and the bytes for the landing buffer.
struct Packet {
    seq: u32,
    land: Vec<u8>,
}

/// What is on the cables between the dummy cards one [`crate::DummyOpener`] opens: each card is
/// its own transport on its own thread. By receiving end, oldest first.
#[derive(Clone, Default)]
pub struct Wires(Arc<Mutex<HashMap<End, Vec<Packet>>>>);

impl Wires {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<End, Vec<Packet>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Card `card` is opened anew: nothing sent to an earlier opening of it arrives.
    pub(crate) fn reopen(&self, card: u16) {
        self.lock().retain(|end, _| end.0 != card);
    }

    /// `m`, whose E1 ends `cable` at `from`, was told to send `seq`: to the cable's other end.
    pub(crate) fn send(&self, cables: &[Cable], from: End, m: &Sparse, seq: u32) {
        if seq == 0 || !e1_running(m) {
            return;
        }
        let Some(to) = peer(cables, from) else {
            return;
        };
        let staged = m.r32(mover::SEND_SRC_X) == mover::NO_TILE;
        let landed = m.r32(mover::SEND_DST_X) == mover::NO_TILE;
        let mut land = Vec::new();
        if staged && landed {
            land.resize(m.r32(mover::SEND_LEN).min(mover::MAX_LEN) as usize, 0);
            m.read(mover::TX_STAGE, &mut land);
        }
        self.lock()
            .entry(to)
            .or_default()
            .push(Packet { seq, land });
    }

    /// What has been sent to `at`, put in its memory `m`, if its E1 runs.
    pub(crate) fn receive(&self, at: End, m: &mut Sparse) {
        if !e1_running(m) {
            return;
        }
        for p in self.lock().remove(&at).unwrap_or_default() {
            m.write(mover::RX_LAND, &p.land);
            m.w32(mover::RECEIVED, p.seq);
        }
    }
}

/// The other end of `end`'s cable.
fn peer(cables: &[Cable], end: End) -> Option<End> {
    cables.iter().find_map(|c| {
        if c.a == end {
            Some(c.b)
        } else if c.b == end {
            Some(c.a)
        } else {
            None
        }
    })
}

/// The endpoint at `tile`, raw or translated, on a chip whose `ENABLED_ETH` is `mask`.
pub(crate) fn endpoint(mask: u32, tile: (u8, u8)) -> Option<u8> {
    let (x, y) = raw_of(mask, tile).unwrap_or(tile);
    let ep = ENDPOINT_X.iter().position(|&e| e == x)? as u8;
    (y == grid::ETHERNET_ROW).then_some(ep)
}

fn e1_running(m: &Sparse) -> bool {
    m.r32(eth::SOFT_RESET_0) & EthCore::E1.soft_reset_bit() == 0
}

pub(crate) fn on_write(m: &mut Sparse, before: u32, addr: u64, src: &[u8], _fx: &mut Effects) {
    if src.len() != 4 {
        return;
    }
    let new = u32::from_le_bytes(src.try_into().unwrap());
    let bit = EthCore::E1.soft_reset_bit();
    match addr {
        eth::SOFT_RESET_0 if before & bit != 0 && new & bit == 0 => {
            m.w32(eth::MAILBOX_BASE + offset::STATUS, status::RUNNING);
        }
        mover::queue::QUIESCE if new != 0 && e1_running(m) => m.w32(mover::queue::QUIESCED, 1),
        mover::SEND_SEQ if new != 0 && e1_running(m) => {
            m.w32(mover::ERROR, 0);
            m.w32(mover::SENT, new);
            m.w32(mover::ACKED, new);
        }
        _ => {}
    }
}

/// The raw coordinate of the enabled Ethernet tile translated to `tile` (`EthTile::translated`)
/// on a chip whose `ENABLED_ETH` is `mask`; `None` for any other coordinate.
pub(crate) fn raw_of(mask: u32, tile: (u8, u8)) -> Option<(u8, u8)> {
    if tile.1 != grid::ETHERNET_TRANSLATED_ROW {
        return None;
    }
    let e = tt_isa::eth::Ethernet::from_enabled_mask(mask)?;
    let found = e
        .tiles()
        .filter_map(|x| e.tile(x))
        .find(|t| t.translated() == Some(tile))
        .map(|t| (t.x(), grid::ETHERNET_ROW));
    found
}

/// A word E1 keeps that the host reads, worked out as the host reads it. `ISSUED`: the transfers
/// its queue has sent, each sent once its doorbell reaches it -- the local `READY`, or the
/// Tensix word `DOORBELL_X/Y/ADDR` names, which the lists' credits ring -- bounded by a nonzero
/// `LIMIT`, or with none by the list loaded (`BASE + LEN`, `Mover::load_queue`). A streamed list
/// (`tt_kernels::link::QueueStream`) runs through its ring of `LEN` slots past `BASE + LEN`, as
/// far as the host has refilled it and advanced `LIMIT`: E1 itself wraps its list and stops only
/// at `LIMIT`.
pub(crate) fn derived(
    tile: (u8, u8),
    addr: u64,
    tiles: &mut HashMap<(u8, u8), Sparse>,
) -> Option<u32> {
    if addr != mover::queue::ISSUED {
        return None;
    }
    let m = tiles.get(&tile)?;
    let (len, base, limit) = (
        m.r32(mover::queue::LEN),
        m.r32(mover::queue::BASE),
        m.r32(mover::queue::LIMIT),
    );
    let x = m.r32(mover::queue::DOORBELL_X);
    let bell = if x == mover::NO_TILE || len == 0 {
        m.r32(mover::queue::READY)
    } else {
        let (y, at) = (
            m.r32(mover::queue::DOORBELL_Y),
            m.r32(mover::queue::DOORBELL_ADDR),
        );
        tiles
            .get(&(x as u8, y as u8))
            .map_or(0, |t| t.r32(u64::from(at)))
    };
    let ahead = |a: u32, b: u32| (a.wrapping_sub(b) as i32) > 0;
    let mut issued = m.r32(mover::queue::ISSUED);
    let top = if limit != 0 {
        limit
    } else {
        base.wrapping_add(len)
    };
    let reach = if ahead(bell, top) { top } else { bell };
    if ahead(reach, issued) {
        issued = reach;
    }
    tiles.get_mut(&tile)?.w32(mover::queue::ISSUED, issued);
    Some(issued)
}

pub(crate) fn describe(addr: u64) -> String {
    let names = [
        (eth::SOFT_RESET_0, "SOFT_RESET_0"),
        (eth::MAILBOX_BASE + offset::STATUS, "E1 STATUS"),
        (mover::ACKED, "ACKED"),
        (mover::SENT, "SENT"),
        (mover::ERROR, "ERROR"),
        (mover::queue::ISSUED, "queue ISSUED"),
        (mover::queue::READY, "queue READY"),
        (mover::queue::QUIESCED, "queue QUIESCED"),
    ];
    names.iter().find(|(a, _)| *a == addr).map_or_else(
        || format!("Ethernet word {addr:#x}"),
        |(_, n)| format!("Ethernet word {n}"),
    )
}
