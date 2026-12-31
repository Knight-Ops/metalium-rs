//! The mesh's bring-up proof on silicon, cards 0 and 1 (`Mesh::new`, `tt_kernels::mesh::LinkProof`;
//! the simulator's twin is `step396_link_bringup`, whose faults are forged).
//!
//! The fault (2026-12-20, runs 1797738405 and 1797744233-1797744407): card 0 reset, then card 1 in
//! a separate call, after two-card traffic. Card 1, still old, resends its last packets into the
//! fresh card 0, which takes them; then card 1 restarts at TT-link sequence 0 while card 0 expects
//! N > 0, so card 0 drops everything card 1 sends as a duplicate and acknowledges it as delivered:
//! the first exchange waits forever. `Mesh::new` now refuses such links by name in bounded time.
//!
//! The test never resets a card: the caller does, between runs, and says which state the cards are
//! in with `TT_LINK_BRINGUP`:
//!
//! * `fresh` (the default): both cards reset in one call (`cargo xtask card-reset` under
//!   `tt-lock.sh all`), or not reset since their last mesh. `Mesh::new` passes, and a few
//!   exchanges each way are bit for bit what was sent: the two-card traffic the next mode needs.
//! * `stale`: after a `fresh` run, card 0 reset and then card 1 in a separate call
//!   (`tt-smi -r 0000:01:00.0`, then `tt-smi -r 0000:02:00.0`). `Mesh::new` is refused with
//!   `MeshError::LinkProof` naming a direction `card 1 -> card 0` and the remedy, within the
//!   proof's bound (`LINK_PROOF_BOUND`) of starting it: the whole `Mesh::new`, E1 starts included,
//!   within 5 s. A pass, or a refusal that names no `card 1 -> card 0` direction, fails the gate
//!   (the error prints the four ends either way).
//! * `single`: after a `fresh` run, card 0 reset alone (`tt-smi -r 0000:01:00.0`): a card reset
//!   while its peer keeps running sets the same trap for the next two-card run. `Mesh::new` is
//!   refused with `MeshError::LinkProof` and the remedy, any direction, within 5 s.
//!
//! ```text
//! tt-lock.sh all cargo xtask card-reset
//! TT_LINK_BRINGUP=fresh tt-lock.sh all cargo xtask silicon --release --device all --filter silicon_link_bringup
//! tt-lock.sh all sh -c 'tt-smi -r 0000:01:00.0 && tt-smi -r 0000:02:00.0'
//! TT_LINK_BRINGUP=stale tt-lock.sh all cargo xtask silicon --release --device all --filter silicon_link_bringup
//! tt-lock.sh all cargo xtask card-reset
//! TT_LINK_BRINGUP=fresh tt-lock.sh all cargo xtask silicon --release --device all --filter silicon_link_bringup
//! tt-lock.sh all tt-smi -r 0000:01:00.0
//! TT_LINK_BRINGUP=single tt-lock.sh all cargo xtask silicon --release --device all --filter silicon_link_bringup
//! tt-lock.sh all cargo xtask card-reset
//! ```

#![cfg(feature = "silicon")]

use std::time::{Duration, Instant};

use tt_device::tlb::WindowKind;
use tt_device::{Device, PowerPolicy};
use tt_kernels::link::Link;
use tt_kernels::mesh::{Mesh, MeshError};
use tt_kernels::session::{Session, TileChoice};
use tt_ttsim::fork_scope;

type Dev = Device<tt_kmd::Kmd>;

/// Card `c`'s two ends' TT-link receive state (RX queue 2's `LOCAL_RX_SEQ_NUM`,
/// `REMOTE_RX_SEQ_NUM`, `PACKET_DROP_CNT`), printed under `when`: reads only, through a window of
/// the device's own.
fn print_card_ends(when: &str, c: usize, d: &mut Dev, links: [Link; 2]) {
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    for (l, link) in links.iter().enumerate() {
        let t = if c == 0 { link.a } else { link.b };
        let role = if c == l { "sender" } else { "receiver" };
        let q = d
            .eth_data_queue_seq(&w, t)
            .map_or_else(|e| format!("not read ({e})"), |q| q.to_string());
        eprintln!("ends {when}: link {l} card {c} ({role}): {q}");
    }
    d.free_window(w);
}

/// The four ends ([`print_card_ends`]), card 0's then card 1's.
fn print_ends(when: &str, a: &mut Dev, b: &mut Dev, links: [Link; 2]) {
    print_card_ends(when, 0, a, links);
    print_card_ends(when, 1, b, links);
}

/// [`print_ends`] once the sessions are gone (a refused `Mesh::new` dropped them): each card
/// opened minimally, under `PowerPolicy::Manual` (no power message), no session.
fn print_ends_unopened(when: &str, links: [Link; 2]) {
    let open = |c: u16| {
        Device::open_with_power(tt_kmd::Kmd::open(c).unwrap(), PowerPolicy::Manual).unwrap()
    };
    let (mut a, mut b) = (open(0), open(1));
    print_ends(when, &mut a, &mut b, links);
}

/// What `Mesh::new` returned, how long it took and the links, on sessions of two tiles a card;
/// the four ends printed before it.
fn mesh_new(f: impl FnOnce(Result<Mesh<tt_kmd::Kmd>, MeshError>, Duration, [Link; 2])) {
    if let Err(e) = fork_scope(|| {
        let mut sessions = Vec::new();
        for card in [0u16, 1] {
            let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::Count(2))
                .unwrap_or_else(|e| panic!("card {card}: {e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            sessions.push(s);
        }
        let links = {
            let [a, b] = &mut sessions[..] else {
                unreachable!()
            };
            let (da, db) = (a.device(), b.device());
            let wa = da.alloc_window(WindowKind::TwoMib).unwrap();
            let wb = db.alloc_window(WindowKind::TwoMib).unwrap();
            let links =
                tt_tests::bench::wait_for_links(da, &wa, db, &wb, 2, Duration::from_secs(10));
            da.free_window(wa);
            db.free_window(wb);
            links
        };
        let links = [links[0], links[1]];
        {
            let [a, b] = &mut sessions[..] else {
                unreachable!()
            };
            print_ends("before Mesh::new", a.device(), b.device(), links);
        }
        let sessions: [Session<tt_kmd::Kmd>; 2] = sessions.try_into().ok().unwrap();
        let started = Instant::now();
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1);
        f(mesh, started.elapsed(), links);
    }) {
        panic!("{e}");
    }
}

fn values(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / 4096.0)
        .collect()
}

#[test]
fn mesh_new_proves_the_links_or_refuses_them_by_name() {
    let mode = std::env::var("TT_LINK_BRINGUP").unwrap_or_else(|_| "fresh".into());
    match mode.as_str() {
        "fresh" => mesh_new(|mesh, took, links| {
            let mut mesh = mesh.unwrap_or_else(|e| {
                panic!("Mesh::new refused links reset in one call (or not reset): {e}")
            });
            eprintln!("Mesh::new, the proof included: {took:?}");
            // Two-card traffic, each way, checked bit for bit.
            let (m, n) = (32, 256);
            for round in 0..4u32 {
                let mut own = Vec::new();
                for c in 0..2 {
                    let v = values(round * 2 + c as u32 + 1, m * n);
                    let t = mesh.card(c).upload(&v, m, n).unwrap();
                    own.push((v, t));
                }
                let got = mesh.exchange([&own[0].1, &own[1].1]).unwrap();
                mesh.sync().unwrap();
                for c in 0..2 {
                    let r = mesh.card(c).download(&got[c]).unwrap();
                    assert!(
                        r.iter()
                            .zip(&own[1 - c].0)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "round {round}: card {c} received card {}'s tensor",
                        1 - c
                    );
                }
            }
            for c in 0..2 {
                print_card_ends("after the exchanges", c, mesh.card(c).device(), links);
            }
        }),
        // Card 0 then card 1 a call each: card 0 takes card 1's old resends, then drops card 1's
        // new sends.
        "stale" => refused(Some(", card 1 -> card 0: ")),
        // Card 0 alone: the same trap, whichever direction the proof finds first.
        "single" => refused(None),
        other => panic!("TT_LINK_BRINGUP={other}: expected fresh, stale or single"),
    }
}

/// `Mesh::new` refused by name, within 5 s, naming `direction` if given.
fn refused(direction: Option<&str>) {
    mesh_new(|mesh, took, links| {
        let err = match mesh {
            Ok(mut m) => panic!(
                "Mesh::new passed links reset card by card ({took:?}); the cards: {}",
                m.diagnose()
            ),
            Err(e) => e,
        };
        let why = err.to_string();
        eprintln!("Mesh::new refused after {took:?}: {why}");
        print_ends_unopened("after the refusal", links);
        assert!(matches!(err, MeshError::LinkProof { .. }), "{why}");
        assert!(why.contains("link "), "{why}");
        if let Some(d) = direction {
            assert!(why.contains(d), "no {d:?} in {why}");
        }
        assert!(
            why.contains("reset both cards in one call (cargo xtask card-reset)"),
            "{why}"
        );
        assert!(took < Duration::from_secs(5), "refused after {took:?}");
    });
}
