//! The TT-link receive state of the links between two cards, read with a minimal, write-free open:
//! what `cargo xtask card-reset` checks after it resets both cards in one call (dev-only; an
//! example, never shipped).
//!
//! `link_seq <bdf> <bdf>`: the two cards' PCI functions, card 0 first. Each card is opened with
//! the driver's session lock taken and a `Device` under `PowerPolicy::Manual` (no ARC power
//! message), no `Session`, no E1 start or park, no tile reset. It waits up to 10 s for the cards'
//! links to come up and pair (each end Up and naming the other's MAC, as
//! `tt_kernels::link::discover`, in the same order), then reads, at both ends of the first two
//! links, RX queue 2's `LOCAL_RX_SEQ_NUM`, `REMOTE_RX_SEQ_NUM` and `PACKET_DROP_CNT`
//! (`Device::eth_data_queue_seq`). Every write it makes is a TLB window retarget, which it checks.
//!
//! Prints, one per line:
//! ```text
//! card <c> <bdf> /dev/tenstorrent/<n>
//! links <n>
//! end <link> <card> <x> <y> <expects> <acked> <dropped>
//! ```
//! `links` counts the pairs found (fewer than two: no `end` lines).

use std::time::{Duration, Instant};

use tt_device::tlb::WindowKind;
use tt_device::{Device, PowerPolicy, Window};
use tt_isa::eth::{EthTile, Ethernet};
use tt_kmd::Kmd;

type Dev = Device<Kmd>;

/// Every cabled pair between the two cards, card 0's end first, in card 0's tile order
/// (`tt_kernels::link::discover`'s rule and order).
fn pairs(
    a: &mut Dev,
    wa: &Window,
    ga: &Ethernet,
    b: &mut Dev,
    wb: &Window,
    gb: &Ethernet,
) -> Vec<(EthTile, EthTile)> {
    let mut theirs = Vec::new();
    for t in gb.tiles().filter_map(|x| gb.tile(x)) {
        if let Ok(s) = b.eth_link_state(wb, t) {
            if s.is_up() {
                theirs.push((t, s));
            }
        }
    }
    let mut out = Vec::new();
    for t in ga.tiles().filter_map(|x| ga.tile(x)) {
        let Ok(s) = a.eth_link_state(wa, t) else {
            continue;
        };
        if !s.is_up() {
            continue;
        }
        if let Some((u, _)) = theirs
            .iter()
            .find(|(_, o)| Some(o.own_mac) == s.peer_mac && o.peer_mac == Some(s.own_mac))
        {
            out.push((t, *u));
        }
    }
    out
}

fn main() {
    if let Err(e) = run() {
        eprintln!("link_seq: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let bdfs: Vec<String> = std::env::args().skip(1).collect();
    if bdfs.len() != 2 {
        return Err("usage: link_seq <bdf of card 0> <bdf of card 1>".into());
    }
    // The device node of each PCI function.
    let mut nodes = Vec::new();
    for want in &bdfs {
        let mut found = None;
        for n in Kmd::enumerate().map_err(|e| e.to_string())? {
            let k = Kmd::open(n).map_err(|e| format!("/dev/tenstorrent/{n}: {e}"))?;
            if k.bdf() == want {
                found = Some(n);
                break;
            }
        }
        nodes
            .push(found.ok_or_else(|| format!("no /dev/tenstorrent node is PCI function {want}"))?);
    }
    let mut locks = Vec::new();
    let mut devs = Vec::new();
    for (c, &n) in nodes.iter().enumerate() {
        let lock = Kmd::open(n).map_err(|e| e.to_string())?;
        if !lock.lock_card().map_err(|e| e.to_string())? {
            return Err(format!(
                "card {c} (/dev/tenstorrent/{n}) is held by another session"
            ));
        }
        locks.push(lock);
        let dev = Device::open_with_power(
            Kmd::open(n).map_err(|e| e.to_string())?,
            PowerPolicy::Manual,
        )
        .map_err(|e| format!("card {c}: {e}"))?;
        println!("card {c} {} /dev/tenstorrent/{n}", bdfs[c]);
        devs.push(dev);
    }
    let [a, b] = &mut devs[..] else {
        unreachable!()
    };
    let wa = a
        .alloc_window(WindowKind::TwoMib)
        .map_err(|e| e.to_string())?;
    let wb = b
        .alloc_window(WindowKind::TwoMib)
        .map_err(|e| e.to_string())?;
    let ga = a.ethernet_grid(&wa).map_err(|e| format!("card 0: {e}"))?;
    let gb = b.ethernet_grid(&wb).map_err(|e| format!("card 1: {e}"))?;
    let started = Instant::now();
    let links = loop {
        let links = pairs(a, &wa, &ga, b, &wb, &gb);
        if links.len() >= 2 || started.elapsed() > Duration::from_secs(10) {
            break links;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    println!("links {}", links.len());
    if links.len() >= 2 {
        for (l, &(ta, tb)) in links.iter().take(2).enumerate() {
            for (c, d, w, t) in [(0, &mut *a, &wa, ta), (1, &mut *b, &wb, tb)] {
                let q = d
                    .eth_data_queue_seq(w, t)
                    .map_err(|e| format!("link {l} card {c}: {e}"))?;
                println!(
                    "end {l} {c} {} {} {} {} {}",
                    t.coord().x(),
                    t.coord().y(),
                    q.expects,
                    q.acked,
                    q.dropped
                );
            }
        }
    }
    for (c, d) in [(0, &*a), (1, &*b)] {
        let t = d.traffic();
        if t.write_calls != 3 * t.retargets {
            return Err(format!(
                "card {c}: a write other than a TLB window retarget"
            ));
        }
    }
    a.free_window(wa);
    b.free_window(wb);
    drop(locks);
    Ok(())
}
