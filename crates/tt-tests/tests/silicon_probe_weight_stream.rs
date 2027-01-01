//! What a weight-stream product (`tt_kernels::matmul::weight_stream`) costs beside the blocked
//! one the session chooses, at Muse Glimmer 1.5's chunk products: BF16 x BFP8 (`TT_WS_B`: `bfp4` or
//! `bfp2` for another weight) at HiFi2 under the
//! performance contract, release, traced, a card. Every timed product is checked bit for bit
//! against the session's own, eager and replayed.
//!
//! `TT_WS`: `m,k,n:rows,kq,parts,groups,ring:<feed>[/<feed>...];...`, `m,k,n` in elements.
//! `m,k,n:auto` times what the session chooses in a capture, a stream or the blocked product.
//! `cargo xtask bench --release --device 0 --filter silicon_probe_weight_stream`.
//!
//! [`what_bounds_a_stream`] times the same streams with parts of their work left out
//! (`weight_stream::Probe`), a sender's reads and its multicasts, and with chunk boundaries added.
#![cfg(feature = "silicon")]

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::weight_stream::{self, Feed, Probe, Shape, StepForm, Streamed};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad};
use tt_tests::backend::with_session;
use tt_tests::bench::trace_slope_us;
use tt_tests::data::unit_floats;
use tt_tests::harness::BUDGET;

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
    with_session(TileChoice::All, |s| {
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
            let [rows, kq, kparts, groups, ring] = cut[..] else {
                panic!("rows,kq,parts,groups,ring")
            };
            let shape = Shape {
                rows,
                kq,
                parts: kparts,
                groups,
                ring,
            };
            let tflops = |us: f64| 2.0 * (m * k * n) as f64 / us / 1e6;
            if held.as_ref().is_none_or(|h| h.0 != [m, k, n]) {
                if let Some((_, a, b, _)) = held.take() {
                    s.free(a).unwrap();
                    s.free(b).unwrap();
                }
                let bits: Vec<u16> = unit_floats(11, m * k)
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect();
                let a = DramTensor::from_bf16(s.upload_bf16(&bits, m, k).unwrap(), Pad::Zero);
                let w = s.upload(&unit_floats(13, k * n), k, n).unwrap();
                let b = s.store_bfp(&w, BfpFormat::of(stored).unwrap()).unwrap();
                s.free(w).unwrap();
                let product = |s: &mut Session<tt_kmd::Kmd>| {
                    s.matmul_dram_as(
                        &a,
                        &b,
                        (SrcRoute::Tf32FromFp32, Fidelity::HiFi2),
                        BUDGET,
                        Elem::F32,
                    )
                    .unwrap()
                };
                let c = product(s);
                let want = s.download(&c).unwrap();
                s.free(c).unwrap();
                if base {
                    let us = trace_slope_us(s, 3, 2, 7, |s| {
                        let c = product(s);
                        s.free(c).unwrap();
                    });
                    println!(
                        "MEASURE [{m},{k}]@[{k},{n}] the session's: {us:.1} us, {:.1} TFLOPS",
                        tflops(us)
                    );
                }
                held = Some(([m, k, n], a, b, want));
            }
            let (_, a, b, want) = held.as_ref().unwrap();
            if auto {
                let run = |s: &mut Session<tt_kmd::Kmd>| {
                    let route = SrcRoute::Tf32FromFp32;
                    s.matmul_dram_as(a, b, (route, Fidelity::HiFi2), BUDGET, Elem::F32)
                        .unwrap()
                };
                s.set_weight_stream(true);
                let built = weight_stream::built();
                s.begin_trace().unwrap();
                let c = run(s);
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
                assert!(
                    wrong == 0,
                    "[{m},{k}]@[{k},{n}]: a replay differs in {wrong}"
                );
                let us = trace_slope_us(s, 3, 2, 7, |s| {
                    let c = run(s);
                    s.free(c).unwrap();
                });
                s.set_weight_stream(false);
                let what = if streams { "a stream" } else { "blocked" };
                println!(
                    "MEASURE [{m},{k}]@[{k},{n}] chosen, {what}: {us:.1} us, {:.1} TFLOPS",
                    tflops(us)
                );
                continue;
            }
            for name in parts[2].split('/') {
                let f = feed(name);
                let run = |s: &mut Session<tt_kmd::Kmd>| {
                    let product = Streamed {
                        a,
                        b,
                        shape,
                        feed: f,
                        fidelity: Fidelity::HiFi2,
                        out: Elem::F32,
                    };
                    s.matmul_weight_stream(product, BUDGET)
                };
                let c = match run(s) {
                    Ok(c) => c,
                    Err(e) => {
                        println!("MEASURE [{m},{k}]@[{k},{n}] {shape:?} {name}: refused: {e}");
                        continue;
                    }
                };
                let got = s.download(&c).unwrap();
                s.free(c).unwrap();
                let wrong = got
                    .iter()
                    .zip(want)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert!(
                    wrong == 0,
                    "{shape:?} {name}: {wrong} of {} differ",
                    want.len()
                );
                // What is timed is a replay: its result is checked too, the third of three.
                s.begin_trace().unwrap();
                let c = run(s).unwrap();
                let id = s.end_trace().unwrap();
                for _ in 0..3 {
                    s.replay(id).unwrap();
                }
                s.sync().unwrap();
                let got = s.download(&c).unwrap();
                s.release_trace(id).unwrap();
                s.free(c).unwrap();
                let replayed = got
                    .iter()
                    .zip(want)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert!(
                    replayed == 0,
                    "{shape:?} {name}: a replay differs in {replayed}"
                );
                let us = trace_slope_us(s, 3, 2, 7, |s| {
                    let c = run(s).unwrap();
                    s.free(c).unwrap();
                });
                println!(
                    "MEASURE [{m},{k}]@[{k},{n}] {shape:?} {name}: {us:.1} us, {:.1} TFLOPS, {wrong} values differ, {replayed} replayed",
                    tflops(us)
                );
            }
        }
    });
}

/// `values` as a weight in `format`, laid by column.
fn weight(
    s: &mut Session<tt_kmd::Kmd>,
    format: &str,
    values: &[f32],
    k: usize,
    n: usize,
) -> DramTensor {
    if format == "bf16" {
        let bits: Vec<u16> = values.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        return s.upload_bf16_weight(&bits, k, n).unwrap();
    }
    assert_eq!(format, "bfp8", "TT_WS_B: bf16 or bfp8");
    let w = s.upload(values, k, n).unwrap();
    let b = s
        .store_bfp(&w, BfpFormat::of(TileFormat::BFP8).unwrap())
        .unwrap();
    s.free(w).unwrap();
    b
}

/// An arm of [`what_bounds_a_stream`]: `+` between what it does.
fn arm(name: &str) -> (Feed, Probe) {
    let (mut feed, mut p) = (Feed::Stream, Probe::default());
    for part in name.split('+') {
        match part {
            "built" => {}
            "noread" => p.no_read = true,
            "nodata" => p.no_data = true,
            "free" => (p.no_read, p.no_data) = (true, true),
            "half" => (p.no_read, p.no_data, p.alternate) = (true, true, true),
            // No unit waits for another's chunks: each has its own `B`, not read.
            "alone" => (feed, p.no_read) = (Feed::Own, true),
            "cut" => p.cut = true,
            "empty" => p.empty += 1,
            "nosetup" => p.no_setup = true,
            "nostrip" => p.no_strip = true,
            "onetile" => p.one_tile = true,
            "norewrite" => p.no_rewrite = true,
            "pushed" => p.step = StepForm::Pushed,
            "replayed" => p.step = StepForm::Replayed,
            // The kernels alone: both operands in L1, unread.
            "l1" => (feed, p.no_read, p.no_strip) = (Feed::Own, true, true),
            other => panic!("an arm: {other}"),
        }
    }
    (feed, p)
}

/// A stream's time with its parts left out, one process, the arms there and back. As built, the
/// product is the blocked one's bit for bit, and so it is with kernels cut, batches added or setups
/// left out; without its reads or multicasts it must not be (the arm took something out), and only
/// the time means anything.
///
/// `TT_WS_BOUND`: `m,k,n:rows,kq,parts,groups,ring:<arm>/<arm>...;...`. `TT_WS_B` (`bf16` too) and
/// `TT_WS_FIDELITY` (`hifi4`, `hifi2` or `lofi`) choose the weight's format and the fidelity.
/// `TT_WS_METER=1` (a `--profile` build) meters each arm in place of timing it, with the hardware
/// counters that `TT_PROFILE_COUNTERS` names.
#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_probe_weight_stream::what_bounds"]
fn what_bounds_a_stream() {
    const EVERY: &str = "built/noread/nodata/half/free/alone";
    const FEW: &str = "built/free/alone";
    // What a chunk's boundary costs, by adding boundaries and parts of them.
    const PARTS: &str =
        "built+nosetup/built+cut/free+empty/free+empty+empty/free+cut/free+nosetup/\
                         free+cut+nosetup/alone+empty/alone+cut/alone+nosetup/alone+cut+nosetup";
    let cases = std::env::var("TT_WS_BOUND").unwrap_or_else(|_| {
        [
            ("960,6656,19968:2,26,2,4,3", EVERY),
            ("960,6656,19968:2,26,2,4,3", PARTS),
            ("960,6656,19968:2,13,2,4,3", FEW),
            ("960,6656,19968:2,18,2,4,3", FEW),
            ("960,9984,6656:2,26,4,2,3", FEW),
            ("960,9984,6656:2,26,4,2,3", PARTS),
        ]
        .map(|(shape, arms)| format!("{shape}:{arms}"))
        .join(";")
    });
    let stored = std::env::var("TT_WS_B").unwrap_or_else(|_| "bfp8".into());
    let fidelity = match std::env::var("TT_WS_FIDELITY").as_deref() {
        Ok("hifi4") => Fidelity::HiFi4,
        Err(_) | Ok("hifi2") => Fidelity::HiFi2,
        Ok("lofi") => Fidelity::Lo,
        Ok(other) => panic!("TT_WS_FIDELITY: hifi4, hifi2 or lofi, not {other}"),
    };
    with_session(TileChoice::All, |s| {
        s.set_batching(true).unwrap();
        s.set_barrier_prune(false);
        s.set_weight_stream(false);
        println!(
            "MEASURE a {stored} weight, {fidelity:?}, tiles {:?}",
            s.tiles()
        );
        let mut held: Option<([usize; 3], DramTensor, DramTensor, Vec<f32>)> = None;
        for case in cases.split(';') {
            let parts: Vec<&str> = case.trim().split(':').collect();
            let numbers = |v: &str| -> Vec<usize> {
                v.split(',').map(|x| x.trim().parse().unwrap()).collect()
            };
            let [m, k, n] = numbers(parts[0])[..] else {
                panic!("m,k,n")
            };
            let [rows, kq, kparts, groups, ring] = numbers(parts[1])[..] else {
                panic!("rows,kq,parts,groups,ring")
            };
            let shape = Shape {
                rows,
                kq,
                parts: kparts,
                groups,
                ring,
            };
            if held.as_ref().is_none_or(|h| h.0 != [m, k, n]) {
                if let Some((_, a, b, _)) = held.take() {
                    s.free(a).unwrap();
                    s.free(b).unwrap();
                }
                let bits: Vec<u16> = unit_floats(11, m * k)
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect();
                let a = DramTensor::from_bf16(s.upload_bf16(&bits, m, k).unwrap(), Pad::Zero);
                let b = weight(s, &stored, &unit_floats(13, k * n), k, n);
                let c = s
                    .matmul_dram_as(
                        &a,
                        &b,
                        (SrcRoute::Tf32FromFp32, fidelity),
                        BUDGET,
                        Elem::F32,
                    )
                    .unwrap();
                let want = s.download(&c).unwrap();
                s.free(c).unwrap();
                held = Some(([m, k, n], a, b, want));
            }
            let (_, a, b, want) = held.as_ref().unwrap();
            let run = |s: &mut Session<tt_kmd::Kmd>, feed: Feed| {
                let product = Streamed {
                    a,
                    b,
                    shape,
                    feed,
                    fidelity,
                    out: Elem::F32,
                };
                s.matmul_weight_stream(product, BUDGET)
            };
            let arms: Vec<&str> = parts[2].split('/').map(str::trim).collect();
            let there = arms.iter().map(|a| (*a, "there"));
            for (name, way) in there.chain(arms.iter().rev().map(|a| (*a, "back"))) {
                let (feed, probe) = arm(name);
                weight_stream::probe(probe);
                let c = match run(s, feed) {
                    Ok(c) => c,
                    Err(e) => {
                        println!("MEASURE [{m},{k}]@[{k},{n}] {shape:?} {name}: refused: {e}");
                        continue;
                    }
                };
                let got = s.download(&c).unwrap();
                s.free(c).unwrap();
                let wrong = got
                    .iter()
                    .zip(want)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                // `TT_WS_METER=1` (a `--profile` build): what the roles did, in place of the time.
                if std::env::var("TT_WS_METER").as_deref() == Ok("1") {
                    if way == "there" {
                        let set = std::env::var("TT_PROFILE_COUNTERS").ok();
                        let set = set.map(|set| set.parse().unwrap());
                        tt_tests::pipeline_meter::pipeline_counted(s, name, set, &[], 0, |s| {
                            run(s, feed).unwrap()
                        });
                    }
                    continue;
                }
                let right = !(probe.no_read
                    || probe.no_data
                    || probe.no_strip
                    || probe.one_tile
                    || probe.no_rewrite);
                // A strip not read may still lie in L1 from the arm before, and the product be right.
                let may = right || probe.no_strip;
                assert!(
                    if right { wrong == 0 } else { may || wrong > 0 },
                    "{shape:?} {name}: {wrong} values differ"
                );
                let us = trace_slope_us(s, 3, 2, 7, |s| {
                    let c = run(s, feed).unwrap();
                    s.free(c).unwrap();
                });
                let tflops = 2.0 * (m * k * n) as f64 / us / 1e6;
                println!(
                    "MEASURE bound [{m},{k}]@[{k},{n}] kq {kq} parts {kparts} groups {groups} \
                     {name} {way}: {us:.1} us, {tflops:.1} TFLOPS"
                );
            }
            weight_stream::probe(Probe::default());
        }
    });
}
