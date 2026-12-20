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
use tt_kernels::mesh::{Mesh, MeshError};
use tt_kernels::session::{Session, TileChoice};
use tt_ttsim::fork_scope;

/// What `Mesh::new` returned and how long it took, on sessions of two tiles a card.
fn mesh_new(f: impl FnOnce(Result<Mesh<tt_kmd::Kmd>, MeshError>, Duration)) {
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
        let sessions: [Session<tt_kmd::Kmd>; 2] = sessions.try_into().ok().unwrap();
        let started = Instant::now();
        let mesh = Mesh::new(sessions, [links[0], links[1]], tt_firmware_images::ETH_E1);
        f(mesh, started.elapsed());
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
        "fresh" => mesh_new(|mesh, took| {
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
    mesh_new(|mesh, took| {
        let err = match mesh {
            Ok(mut m) => panic!(
                "Mesh::new passed links reset card by card ({took:?}); the cards: {}",
                m.diagnose()
            ),
            Err(e) => e,
        };
        let why = err.to_string();
        eprintln!("Mesh::new refused after {took:?}: {why}");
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
    })
}
