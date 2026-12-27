//! What a weight-stream product (`tt_kernels::matmul::weight_stream`) costs beside the blocked
//! one the session chooses, at Muse Glimmer 1.5's chunk products: BF16 x BFP8 (`TT_WS_B`: `bfp4` or
//! `bfp2` for another weight) at HiFi2 under the
//! performance contract, release, traced, a card. Every timed product is checked bit for bit
//! against the session's own, eager and replayed.
//!
//! `TT_WS`: `m,k,n:rows,kq,parts,groups,ring:<feed>[/<feed>...];...`, `m,k,n` in elements.
//! `m,k,n:auto` times what the session chooses in a capture, a stream or the blocked product.
//! `cargo xtask bench --release --device 0 --filter silicon_probe_weight_stream`.
#![cfg(feature = "silicon")]

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::weight_stream::{self, Feed, Shape};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad};
use tt_tests::bench::trace_slope_us;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

/// Values in about [-1, 1] with every mantissa bit live.
fn floats(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn feed(name: &str) -> Feed {
    match name {
        "own" => Feed::Own,
        "stream" => Feed::Stream,
        other => panic!("a feed: own or stream, not {other}"),
    }
}

#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_weight_stream"]
fn weight_stream_products() {
    let cases =
        std::env::var("TT_WS").unwrap_or_else(|_| "960,6656,19968:2,26,2,4,3:stream".into());
    let stored = match std::env::var("TT_WS_B").as_deref() {
        Err(_) | Ok("bfp8") => TileFormat::BFP8,
        Ok("bfp4") => TileFormat::BFP4,
        Ok("bfp2") => TileFormat::BFP2,
        Ok(other) => panic!("TT_WS_B: bfp8, bfp4 or bfp2, not {other}"),
    };
    let base = std::env::var("TT_WS_BASE").as_deref() != Ok("0");
    fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        // The copies timed do not depend on each other: pruned, a copy's start would run under the
        // last one's end, which in a model it follows.
        s.set_barrier_prune(std::env::var("TT_WS_PRUNE").as_deref() == Ok("1"));
        // The session's own is the blocked product, not its choice of a stream.
        s.set_weight_stream(false);
        println!("MEASURE a {stored:?} weight, tiles {:?}", s.tiles());
        let mut held: Option<([usize; 3], DramTensor, DramTensor, Vec<f32>)> = None;
        for case in cases.split(';') {
            let parts: Vec<&str> = case.trim().split(':').collect();
            let numbers = |v: &str| -> Vec<usize> {
                v.split(',').map(|x| x.trim().parse().unwrap()).collect()
            };
            let dims = numbers(parts[0]);
            let auto = parts[1] == "auto";
            let cut = if auto { vec![0; 5] } else { numbers(parts[1]) };
            let [m, k, n] = dims[..] else { panic!("m,k,n") };
            let [rows, kq, kparts, groups, ring] = cut[..] else { panic!("rows,kq,parts,groups,ring") };
            let shape = Shape { rows, kq, parts: kparts, groups, ring };
            let tflops = |us: f64| 2.0 * (m * k * n) as f64 / us / 1e6;
            if held.as_ref().is_none_or(|h| h.0 != [m, k, n]) {
                if let Some((_, a, b, _)) = held.take() {
                    s.free(a).unwrap();
                    s.free(b).unwrap();
                }
                let bits: Vec<u16> = floats(11, m * k)
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect();
                let a = DramTensor::from_bf16(s.upload_bf16(&bits, m, k).unwrap(), Pad::Zero);
                let w = s.upload(&floats(13, k * n), k, n).unwrap();
                let b = s.store_bfp(&w, BfpFormat::of(stored).unwrap()).unwrap();
                s.free(w).unwrap();
                let product = |s: &mut Session<tt_kmd::Kmd>| {
                    s.matmul_dram_as(&a, false, &b, false, SrcRoute::Tf32FromFp32, Fidelity::HiFi2, BUDGET, Elem::F32)
                        .unwrap()
                };
                let c = product(&mut s);
                let want = s.download(&c).unwrap();
                s.free(c).unwrap();
                if base {
                    let us = trace_slope_us(&mut s, 3, 2, 7, |s| {
                        let c = product(s);
                        s.free(c).unwrap();
                    });
                    println!("MEASURE [{m},{k}]@[{k},{n}] the session's: {us:.1} us, {:.1} TFLOPS", tflops(us));
                }
                held = Some(([m, k, n], a, b, want));
            }
            let (_, a, b, want) = held.as_ref().unwrap();
            if auto {
                let run = |s: &mut Session<tt_kmd::Kmd>| {
                    let route = SrcRoute::Tf32FromFp32;
                    s.matmul_dram_as(a, false, b, false, route, Fidelity::HiFi2, BUDGET, Elem::F32)
                        .unwrap()
                };
                s.set_weight_stream(true);
                let built = weight_stream::built();
                s.begin_trace().unwrap();
                let c = run(&mut s);
                let id = s.end_trace().unwrap();
                let streams = weight_stream::built() > built;
                for _ in 0..3 {
                    s.replay(id).unwrap();
                }
                s.sync().unwrap();
                let got = s.download(&c).unwrap();
                s.release_trace(id).unwrap();
                s.free(c).unwrap();
                let wrong = got
                    .iter()
                    .zip(want)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert!(wrong == 0, "[{m},{k}]@[{k},{n}]: a replay differs in {wrong}");
                let us = trace_slope_us(&mut s, 3, 2, 7, |s| {
                    let c = run(s);
                    s.free(c).unwrap();
                });
                s.set_weight_stream(false);
                let what = if streams { "a stream" } else { "blocked" };
                println!("MEASURE [{m},{k}]@[{k},{n}] chosen, {what}: {us:.1} us, {:.1} TFLOPS", tflops(us));
                continue;
            }
            for name in parts[2].split('/') {
                let f = feed(name);
                let run = |s: &mut Session<tt_kmd::Kmd>| {
                    s.matmul_weight_stream(a, b, shape, Fidelity::HiFi2, Elem::F32, f, BUDGET)
                };
                let c = match run(&mut s) {
                    Ok(c) => c,
                    Err(e) => {
                        println!("MEASURE [{m},{k}]@[{k},{n}] {shape:?} {name}: refused: {e}");
                        continue;
                    }
                };
                let got = s.download(&c).unwrap();
                s.free(c).unwrap();
                let wrong = got.iter().zip(want).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                assert!(wrong == 0, "{shape:?} {name}: {wrong} of {} differ", want.len());
                // What is timed is a replay: its result is checked too, the third of three.
                s.begin_trace().unwrap();
                let c = run(&mut s).unwrap();
                let id = s.end_trace().unwrap();
                for _ in 0..3 {
                    s.replay(id).unwrap();
                }
                s.sync().unwrap();
                let got = s.download(&c).unwrap();
                s.release_trace(id).unwrap();
                s.free(c).unwrap();
                let replayed = got.iter().zip(want).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                assert!(replayed == 0, "{shape:?} {name}: a replay differs in {replayed}");
                let us = trace_slope_us(&mut s, 3, 2, 7, |s| {
                    let c = run(s).unwrap();
                    s.free(c).unwrap();
                });
                println!(
                    "MEASURE [{m},{k}]@[{k},{n}] {shape:?} {name}: {us:.1} us, {:.1} TFLOPS, {wrong} values differ, {replayed} replayed",
                    tflops(us)
                );
            }
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}
