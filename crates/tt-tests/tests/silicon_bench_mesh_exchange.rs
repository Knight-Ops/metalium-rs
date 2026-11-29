//! F2's third bench (`docs/plans/tensor-parallelism.md` T1/T3): the gather a
//! split decode step pays, as the step will pay it -- a session on every tile
//! of each card ([`tt_kernels::mesh::Mesh`]), one exchange op on each card
//! (`CREDIT` the sending E1, `WAIT_CREDIT` the other card's half, its barrier),
//! vectored transfers GDDR to GDDR, inside a trace.
//!
//! `cargo xtask bench --filter silicon_bench_mesh_exchange` (cards 0 and 1)
//!
//! A trace of `CHAIN` exchanges, each sending what the last one received, so
//! each waits for the one before on both cards: a replay's host time over
//! `CHAIN` is one exchange on the critical path, `g` in the plan's prediction
//! (kill criterion 1: above 15 us). Sizes are a decode row's halves in bytes
//! (F32 `[1, 512]` and `[1, 2048]`: whole 32-row tiles, the bytes of BF16
//! `[1, 1024]` and `[1, 4096]`). Checked bit for bit after the replays (an
//! even number of swaps leaves each card its own row). The eager exchange
//! (enqueue, then sync both cards) is reported beside it: what the
//! data-parallel lane's host-driven use pays.

#![cfg(feature = "silicon")]
// `c` names a card: it indexes the mesh and each card's rows alike.
#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use tt_device::tlb::WindowKind;
use tt_kernels::link::discover;
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::DramTensor;
use tt_tests::bench::{pattern, report, Stats};
use tt_ttsim::fork_scope;

/// Exchanges a trace holds: a 1.7B step's 96 gathers.
const CHAIN: usize = 96;
const WARMUPS: usize = 3;
const RUNS: usize = 9;
const EAGER: usize = 20;
const KILL_US: f64 = 15.0;

fn with_mesh(f: impl FnOnce(&mut Mesh<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut sessions = Vec::new();
        for card in [0u16, 1] {
            let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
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
            let (ga, gb) = (
                da.ethernet_grid(&wa).unwrap(),
                db.ethernet_grid(&wb).unwrap(),
            );
            discover(da, &wa, &ga, db, &wb, &gb).unwrap()
        };
        assert!(links.len() >= 2, "both links up: {links:?}");
        let sessions: [Session<tt_kmd::Kmd>; 2] = sessions.try_into().ok().unwrap();
        let mut mesh =
            Mesh::new(sessions, [links[0], links[1]], tt_firmware_images::ETH_E1).unwrap();
        f(&mut mesh);
    }) {
        panic!("{e}");
    }
}

fn row(cols: usize, seed: u32) -> Vec<f32> {
    pattern(cols * 4, seed)
        .chunks_exact(4)
        .map(|b| (f32::from(b[0]) - 128.0) / 64.0)
        .collect()
}

#[test]
#[ignore = "benchmark"]
fn traced_exchange_chain() {
    with_mesh(|mesh| {
        let mut verdict = Vec::new();
        for cols in [512usize, 2048] {
            let x: [Vec<f32>; 2] = [row(cols, 1), row(cols, 2)];
            let mut start = Vec::new();
            for c in 0..2 {
                start.push(mesh.card(c).upload(&x[c], 1, cols).unwrap());
            }
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            let mut cur: [DramTensor; 2] = [start[0].clone(), start[1].clone()];
            let mut held = Vec::new();
            for _ in 0..CHAIN {
                let next = mesh.exchange([&cur[0], &cur[1]]).unwrap();
                held.push(cur);
                cur = next;
            }
            let trace = mesh.end_trace().unwrap();
            mesh.sync().unwrap();
            for _ in 0..WARMUPS {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            let mut us = Vec::new();
            for _ in 0..RUNS {
                let t0 = Instant::now();
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
                us.push(t0.elapsed().as_secs_f64() * 1e6 / CHAIN as f64);
            }
            for c in 0..2 {
                let got = mesh.card(c).download(&cur[c]).unwrap();
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x[c].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "card {c}: {CHAIN} swaps did not return its own row"
                );
            }
            let s = Stats::of(us);
            verdict.push((cols, s.median));
            report(
                &format!(
                    "F2 mesh exchange, traced, F32 [1, {cols}] a card ({} KiB of tiles), one exchange",
                    cols * 128 / 1024
                ),
                "us",
                "host",
                s,
            );
            mesh.release(trace).unwrap();
            drop(held);
        }
        for (cols, us) in verdict {
            println!(
                "MEASURE F2 mesh verdict [1, {cols}]: {us:.2} us an exchange, kill line {KILL_US} us: {}",
                if us > KILL_US { "KILLED" } else { "under" }
            );
        }
    });
}

#[test]
#[ignore = "benchmark"]
fn eager_exchange() {
    with_mesh(|mesh| {
        for cols in [512usize, 2048] {
            let x: [Vec<f32>; 2] = [row(cols, 3), row(cols, 4)];
            let t: Vec<DramTensor> = (0..2)
                .map(|c| mesh.card(c).upload(&x[c], 1, cols).unwrap())
                .collect();
            mesh.sync().unwrap();
            let mut us = Vec::new();
            for i in 0..=EAGER {
                let t0 = Instant::now();
                let got = mesh.exchange([&t[0], &t[1]]).unwrap();
                mesh.sync().unwrap();
                if i > 0 {
                    us.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                for c in 0..2 {
                    let v = mesh.card(c).download(&got[c]).unwrap();
                    assert!(
                        v.iter()
                            .zip(&x[1 - c])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "card {c} received the other's row"
                    );
                }
                let [g0, g1] = got;
                mesh.card(0).free(g0).unwrap();
                mesh.card(1).free(g1).unwrap();
            }
            report(
                &format!("F2 mesh exchange, eager (enqueue and sync), F32 [1, {cols}] a card"),
                "us",
                "host",
                Stats::of(us),
            );
        }
    });
}
