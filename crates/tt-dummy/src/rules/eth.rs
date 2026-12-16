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

use std::collections::HashMap;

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
        let peer = cables.iter().find_map(|c| {
            if c.a == (card.card, ep) {
                Some(c.b)
            } else if c.b == (card.card, ep) {
                Some(c.a)
            } else {
                None
            }
        });
        match peer {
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
