//! The multicast rate (`docs/guide/matmul.md`): the rate RISCV NC moves L1 to other units' L1,
//! alone, as a multicast product's sender moves a strip (`tile_op::multicast`). In the product a
//! sender's NC multicast a 64-tile strip at ~20 GB/s, under a NoC link's ~43: is that the
//! multicast's own rate, its requests' size, or its settling?
//!
//! `cargo xtask bench --device 0 --filter silicon_probe_multicast_rate`
//!
//! On a 10x12 rectangle of the card's grid (as `TT_OPERAND_REUSE=mcast TT_CONTRACT_GRID=10x12`
//! runs), unit 0's NC writes a 128 KiB strip to its grid row's other units (an `A` sender's
//! readers), its grid column's (a `B` sender's), and one unit, as multicasts settled once a strip
//! (the product's form), multicasts settled each request, and unicast writes, in requests of 4,
//! 8 and 16 KiB. Each case is timed by the host at `REPEATS` and twice that, the difference a
//! strip (dropping the host's share); every receiver's copy is checked against the pattern.
//! Prints `MCAST <target> <kind> <piece>: <us> us a strip, <GB/s> a receiver`.
#![cfg(feature = "silicon")]

use tt_kernels::session::{ProbeWrites, Session, TileChoice};
use tt_tests::backend::device_index;
use tt_ttsim::fork_scope;

const STRIP: u32 = 128 << 10;
const REPEATS: u32 = 64;
const SAMPLES: usize = 5;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A sender at each end of its row and its column: NC multicasts through NoC #1, which routes
/// toward lower `x` and `y` on the torus, so receivers on one side of the sender are reached by
/// wrapping around the ring. The product's form only (a strip an entry, settled a strip).
#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_multicast_rate"]
fn multicast_rate_by_sender_end() {
    fork_scope(|| {
        let mut s = Session::open_card(
            device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Rect { cols: 12, rows: 10 },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let tiles = s.tiles();
        let t0 = tiles[0];
        let row: Vec<usize> = (0..tiles.len())
            .filter(|&u| tiles[u].y() == t0.y())
            .collect();
        let column: Vec<usize> = (0..tiles.len())
            .filter(|&u| tiles[u].x() == t0.x())
            .collect();
        let end = |units: &[usize], key: &dyn Fn(usize) -> u8, high: bool| -> usize {
            let pick = units.iter().copied();
            if high {
                pick.max_by_key(|&u| key(u)).unwrap()
            } else {
                pick.min_by_key(|&u| key(u)).unwrap()
            }
        };
        let x = |u: usize| tiles[u].x();
        let y = |u: usize| tiles[u].y();
        for (what, units, key) in [("row", &row, &x as &dyn Fn(usize) -> u8), ("column", &column, &y)] {
            for high in [false, true] {
                let sender = end(units, key, high);
                let receivers: Vec<usize> = units.iter().copied().filter(|&u| u != sender).collect();
                let mut us = Vec::new();
                for _ in 0..SAMPLES {
                    let mut time = |repeats| {
                        s.probe_multicast(
                            sender,
                            &receivers,
                            STRIP,
                            STRIP,
                            repeats,
                            ProbeWrites::Multicast { run: true },
                        )
                        .unwrap_or_else(|e| panic!("{what}: {e}"))
                        .as_secs_f64()
                            * 1e6
                    };
                    let once = time(REPEATS);
                    let twice = time(2 * REPEATS);
                    us.push((twice - once) / f64::from(REPEATS));
                }
                let us = median(us);
                println!(
                    "MCAST {what} from its {} end {:?}, {} receivers: {us:.2} us a strip, {:.1} GB/s a receiver",
                    if high { "high" } else { "low" },
                    tiles[sender],
                    receivers.len(),
                    f64::from(STRIP) / us / 1e3
                );
            }
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_multicast_rate"]
fn multicast_rate() {
    fork_scope(|| {
        let mut s = Session::open_card(
            device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Rect { cols: 12, rows: 10 },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let tiles = s.tiles();
        let t0 = tiles[0];
        let row: Vec<usize> = (1..tiles.len())
            .filter(|&u| tiles[u].y() == t0.y())
            .collect();
        let column: Vec<usize> = (1..tiles.len())
            .filter(|&u| tiles[u].x() == t0.x())
            .collect();
        let targets = [("row", row), ("column", column), ("one unit", vec![1])];
        let kinds = [
            (
                "multicast settled a strip",
                ProbeWrites::Multicast { run: true },
            ),
            (
                "multicast settled a request",
                ProbeWrites::Multicast { run: false },
            ),
            ("unicast", ProbeWrites::Unicast),
        ];
        for (target, receivers) in &targets {
            println!(
                "MCAST {target}: {} receivers, sender {t0:?}",
                receivers.len()
            );
            for (kind, writes) in kinds {
                // A whole strip in one entry (`dm::MCAST_LEN_MAX`) for the multicasts.
                let whole = matches!(writes, ProbeWrites::Multicast { .. });
                for piece in [4096u32, 8192, 16384, STRIP] {
                    if piece == STRIP && !whole {
                        continue;
                    }
                    let mut us = Vec::new();
                    for _ in 0..SAMPLES {
                        let mut time = |repeats| {
                            s.probe_multicast(0, receivers, STRIP, piece, repeats, writes)
                                .unwrap_or_else(|e| panic!("{target} {kind} {piece}: {e}"))
                                .as_secs_f64()
                                * 1e6
                        };
                        let once = time(REPEATS);
                        let twice = time(2 * REPEATS);
                        us.push((twice - once) / f64::from(REPEATS));
                    }
                    let us = median(us);
                    let gbps = f64::from(STRIP) / us / 1e3;
                    println!(
                        "MCAST {target} {kind} {piece}: {us:.2} us a strip, {gbps:.1} GB/s a \
                         receiver, {:.1} GB/s delivered",
                        gbps * receivers.len() as f64
                    );
                    println!(
                        "BENCH {{\"kind\":\"result\",\"key\":\"multicast {target} {kind} {piece}\",\
                         \"unit\":\"GB/s\",\"timed\":\"host\",\"median\":{gbps}}}"
                    );
                }
            }
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}
