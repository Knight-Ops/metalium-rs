//! The Ethernet tiles: their base firmware's link state from the fixture's cables, and E1's
//! replies.

use std::collections::HashMap;

use tt_isa::noc::grid;

use super::Effects;
use crate::fixture::{Cable, Card};
use crate::transport::Sparse;

/// Is `tile` an Ethernet tile: raw row 1 at an endpoint's X, or translated row 25?
pub(crate) fn is_eth_tile(tile: (u8, u8)) -> bool {
    (tile.1 == grid::ETHERNET_ROW && tt_isa::eth::ENDPOINT_X.contains(&tile.0))
        || (tile.1 == grid::ETHERNET_TRANSLATED_ROW
            && grid::ETHERNET_TRANSLATED_X.contains(&tile.0))
}

pub(crate) fn install(_card: &Card, _cables: &[Cable], _tiles: &mut HashMap<(u8, u8), Sparse>) {}

pub(crate) fn watched(_addr: u64, _end: u64) -> bool {
    false
}

pub(crate) fn on_write(_m: &mut Sparse, _addr: u64, _src: &[u8], _fx: &mut Effects) {}

pub(crate) fn describe(addr: u64) -> String {
    format!("Ethernet word {addr:#x}")
}
