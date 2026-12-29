//! (`docs/guide/kernel-fusion.md`) **Burn's plain softmax over short rows as one op**
//! (`tt_kernels::tensor::softmax_short_rows`, `Session::softmax_short`; burn-tt routes to it
//! eagerly and from `Tt`'s fusion stream, `fusion::chain::SOFTMAX`, on by default; the gates
//! compare it with the composition through `burn_tt::set_softmax_short`). Inkling's attention
//! residual mix, `softmax(q S^T) S`, runs its softmax over a decode row of `n` states on one
//! unit as four ops (the maximum, `SUB_EXP` by it, the sum, `DIV` by it), each a GDDR round trip
//! inside the mix's entry, and then a refill of `P`'s padding before `P S` (a `fill-pad list`,
//! ~12 us on the card). The one op reads the row once, runs the same four kernels on it in L1,
//! zeroes the padding after `DIV` and claims `Pad::Zero`.
//!
//! The claims, on ttsim (eight units, NaN-primed slots and `Dst`):
//! - **Bit for bit the composition** (ADR 0005): for one decode row of 2 to 32 columns, several
//!   tile rows with ragged rows and columns, and rows of up to eight tiles (a router's experts),
//!   the result equals `Session::reduce` (`Max`), `SUB_EXP` by its column, `Session::reduce`
//!   (`Sum`) and `DIV` by its column run apart, datum for datum. Rows hold NaN, both infinities,
//!   an all `-inf` row, subnormals, signed zeros and values whose exponentials overflow.
//! - **The claim is honest:** the result's `pad()` is `Pad::Zero` and every padding datum of
//!   its raw tiles is `+0.0`.
//! - **Its readers refill nothing:** `P S` (`K` = `P`'s columns, `S` uploaded) and the product of
//!   two short softmaxes along `K` are the composition's (whose padding `Session::meet` refills)
//!   bit for bit, with fewer transfer packets (MEASURE).
//! - **Against burn-flex**, within step32's derived softmax bound on the ordinary rows.
//! - **Through Burn:** `activation::softmax` on `TtBackend`, and Inkling's residual mix and a
//!   router's softmax traced on `Tt` (the fusion stream's pattern), equal the knob off bit for
//!   bit, `TtBackend` eagerly too; traced, the mix's entries and refills fall (MEASURE).
//! - **On two cards** (`burn_tt::tp::TpEngine`, ttsim's two-card mesh): the replicated scores'
//!   one op is the replicated composition bit for bit.
//! - **Its programs:** over a step's and a chunk's shapes (44 decode and chunk rows of 2 to 12
//!   states, two routers), the units keep no more distinct programs, nor bytes, for the one op
//!   than for the composition, and other live rows of the same classes place no new program (the shape is in a mask, not in a program; a
//!   zeroing program a shape filled a unit's cache on the card, run `1796861221`).
//! - **Negative control:** the zeros skipped (`tensor::probe_softmax_short_unzeroed`) while the
//!   claim stays: the padding is not zero, and the product of two short softmaxes along their
//!   columns is wrong.
//! - **The row limit:** the programs limited to a tile row's live rows
//!   are the composition bit for bit, and one 4-row group short is caught (the negative control,
//!   `tensor::probe_softmax_short_rows_short`); the scale (`softmax_short(x, Some(s))`) is the
//!   separate `MUL_SCALAR` then the composition bit for bit, on one card and on two; traced,
//!   `fusion::chain::SCALED_SOFTMAX` takes the residual mix's product into the one op (no
//!   element-wise part before the softmax's row gather), bit for bit the knob off.

#![cfg(not(feature = "silicon"))]

use burn::tensor::{activation, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::{kind_sfpu, EXP_BOUND};
use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
use tt_kernels::tensor::{self, DramTensor, Eltwise, Pad};
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const UNITS: usize = 8;

fn with_session(f: impl FnOnce(&mut Session<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// A row of `cols` values of one of eight patterns: ordinary values (0, 6, 7), one NaN (1), both
/// infinities (2), all `-inf` (3), subnormals and signed zeros (4), exponentials that overflow
/// against the maximum (5: a spread of 200), one `+inf` (6 at column 0 only), large values (7).
fn row(pattern: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..cols)
        .map(|c| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            match pattern % 8 {
                1 if c == cols / 2 => f32::from_bits(0x7fc1_2345),
                2 if c == 0 => f32::INFINITY,
                2 if c == cols - 1 => f32::NEG_INFINITY,
                3 => f32::NEG_INFINITY,
                4 => match c % 4 {
                    0 => f32::from_bits(0x0000_0042),
                    1 => -f32::from_bits(0x0070_0000),
                    2 => -0.0,
                    _ => 0.0,
                },
                5 => u * 100.0,
                6 if c == 0 && cols > 2 => f32::INFINITY,
                7 => u * 3.0e4,
                _ => u * 4.0,
            }
        })
        .collect()
}

/// `[rows, cols]`, row `r` of pattern `first + r`.
fn matrix(rows: usize, cols: usize, first: usize, seed: u64) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| row(first + r, cols, seed + r as u64))
        .collect()
}

/// Ordinary values only (pattern 0): for burn-flex's bound.
fn ordinary(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| row(0, cols, seed * 31 + r as u64))
        .collect()
}

/// Ops over `[32, cols]` of NaN on the units the next op runs on: their slots and `Dst` rows
/// hold NaN when it starts.
fn prime(s: &mut Session<LibTtsim<'_>>, cols: usize) {
    let nan = s.upload(&vec![f32::NAN; 32 * cols], 32, cols).unwrap();
    let col = s.upload(&[f32::NAN; 32], 32, 1).unwrap();
    let a = s
        .eltwise(op(tt_kernels::kind::ADD), &nan, Some(&nan))
        .unwrap();
    let b = s.eltwise(op(kind_sfpu::DIV), &nan, Some(&col)).unwrap();
    for t in [nan, col, a, b] {
        s.free(t).unwrap();
    }
}

/// Today's composition (`burn_tt::ops::activation::softmax` on a resident matrix): the maximum,
/// `SUB_EXP` by it, the sum and `DIV` by it, each the session's own op.
fn composed(s: &mut Session<LibTtsim<'_>>, x: &DramTensor) -> DramTensor {
    let max = s.reduce(x, ReduceOp::Max, Axis::Cols).unwrap();
    let e = s.eltwise(op(kind_sfpu::SUB_EXP), x, Some(&max)).unwrap();
    let sum = s.reduce(&e, ReduceOp::Sum, Axis::Cols).unwrap();
    let p = s.eltwise(op(kind_sfpu::DIV), &e, Some(&sum)).unwrap();
    for t in [max, e, sum] {
        s.free(t).unwrap();
    }
    p
}

/// Every padding datum of `t`'s raw tiles (past its last row or column).
fn padding(s: &mut Session<LibTtsim<'_>>, t: &DramTensor) -> Vec<f32> {
    let raw = s.download_padded(t).unwrap();
    let w = t.cols.div_ceil(32) * 32;
    raw.chunks(w)
        .enumerate()
        .flat_map(|(r, row)| {
            row.iter()
                .enumerate()
                .filter(move |&(c, _)| r >= t.rows || c >= t.cols)
                .map(|(_, &v)| v)
        })
        .collect()
}

/// `a b` (`K` = `a`'s columns) and the transfer packets it queued (a padding refill is some).
fn product(s: &mut Session<LibTtsim<'_>>, a: &DramTensor, b: &DramTensor) -> (Vec<u32>, u64) {
    let before = s.dataflow_stats().transfer_packets;
    let y = s
        .matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
        )
        .unwrap();
    let packets = s.dataflow_stats().transfer_packets - before;
    let v = s.download(&y).unwrap();
    s.free(y).unwrap();
    (bits(&v), packets)
}

/// `(rows, cols, first pattern)`: decode rows (`[1, n]`, the residual mix's `n` states) of
/// ordinary values and of each special pattern, ragged tile rows, wide rows.
const SHAPES: [(usize, usize, usize); 18] = [
    (1, 2, 0),
    (1, 3, 0),
    (1, 5, 0),
    (1, 9, 7),
    (1, 17, 5),
    (1, 31, 0),
    (1, 32, 6),
    (1, 3, 1),
    (1, 5, 2),
    (1, 17, 3),
    (1, 7, 4),
    (3, 40, 6),
    (33, 70, 0),
    (8, 256, 1),
    (5, 200, 3),
    (64, 10, 5),
    (40, 33, 2),
    (2, 129, 7),
];

#[test]
fn the_one_op_is_the_composition_and_its_padding_is_zero() {
    with_session(|s| {
        for (case, &(rows, cols, first)) in SHAPES.iter().enumerate() {
            let what = format!("[{rows}, {cols}] from pattern {first}");
            let v = matrix(rows, cols, first, 7 + case as u64);
            let x = s.upload(&v, rows, cols).unwrap();
            prime(s, cols);
            let want = composed(s, &x);
            let want_v = s.download(&want).unwrap();
            prime(s, cols);
            let got = s.softmax_short(&x, None).unwrap();
            let got_v = s.download(&got).unwrap();
            assert_eq!(
                bits(&got_v),
                bits(&want_v),
                "{what}: the composition's bits"
            );
            assert_eq!(got.pad(), Pad::Zero, "{what}: claims zero padding");
            let pad = padding(s, &got);
            assert!(
                pad.iter().all(|p| p.to_bits() == 0),
                "{what}: every padding datum +0.0 ({} of {} not)",
                pad.iter().filter(|p| p.to_bits() != 0).count(),
                pad.len()
            );
            // The composition's padding is what `Dst` held: not a claim of zero.
            assert_eq!(
                want.pad(),
                Pad::Undefined,
                "{what}: the composition's claim"
            );
            let specials = want_v.iter().filter(|v| !v.is_finite()).count();
            println!(
                "MEASURE softmax short: {what}: bit for bit the composition ({specials} NaN \
                 results among {}), {} padding datums zero",
                want_v.len(),
                pad.len()
            );
            for t in [x, want, got] {
                s.free(t).unwrap();
            }
        }
    });
}

#[test]
fn readers_along_its_columns_refill_nothing() {
    with_session(|s| {
        for n in [2usize, 3, 5, 17, 31] {
            let w = 96;
            // `P S`: the residual mix's second product, `S` `[n, w]` uploaded (zero padding).
            let scores = s.upload(&ordinary(1, n, n as u64), 1, n).unwrap();
            let sv = ordinary(n, w, 100 + n as u64);
            let states = s.upload(&sv, n, w).unwrap();
            let p_old = composed(s, &scores);
            let p_new = s.softmax_short(&scores, None).unwrap();
            let (old, old_packets) = product(s, &p_old, &states);
            let (new, packets) = product(s, &p_new, &states);
            assert_eq!(new, old, "n = {n}: P S, the composition's bits");
            assert!(
                packets < old_packets,
                "n = {n}: P S refills nothing ({packets} packets against {old_packets})"
            );
            // Two short softmaxes along `K`: `P` `[1, n]` by `Q` `[n, w]` (Q's rows the softmax's).
            let qx = s.upload(&ordinary(n, w, 200 + n as u64), n, w).unwrap();
            let q_old = composed(s, &qx);
            let q_new = s.softmax_short(&qx, None).unwrap();
            let (old2, old2_packets) = product(s, &p_old, &q_old);
            let (new2, packets2) = product(s, &p_new, &q_new);
            assert_eq!(new2, old2, "n = {n}: P Q, the composition's bits");
            assert!(packets2 < old2_packets, "n = {n}: P Q refills nothing");
            println!(
                "MEASURE softmax short: n = {n}: P S queued {packets} transfer packets \
                 ({old_packets} with P's padding refilled), P Q {packets2} ({old2_packets}); bit \
                 for bit"
            );
            for t in [scores, states, p_old, p_new, qx, q_old, q_new] {
                s.free(t).unwrap();
            }
        }
    });
}

#[test]
fn negative_control_unzeroed_padding_breaks_the_product() {
    with_session(|s| {
        for n in [3usize, 17] {
            let w = 64;
            let scores = s.upload(&ordinary(1, n, 9 + n as u64), 1, n).unwrap();
            let qx = s.upload(&ordinary(n, w, 300 + n as u64), n, w).unwrap();
            let (p_old, q_old) = (composed(s, &scores), composed(s, &qx));
            let (want, _) = product(s, &p_old, &q_old);
            tensor::probe_softmax_short_unzeroed(true);
            let p = s.softmax_short(&scores, None).unwrap();
            let q = s.softmax_short(&qx, None).unwrap();
            tensor::probe_softmax_short_unzeroed(false);
            assert_eq!(p.pad(), Pad::Zero, "n = {n}: the probe still claims zero");
            // The data still the composition's: only the padding differs.
            let (pv, ov) = (s.download(&p).unwrap(), s.download(&p_old).unwrap());
            assert_eq!(bits(&pv), bits(&ov), "n = {n}: the probe's data");
            let dirty = padding(s, &p).iter().filter(|v| v.to_bits() != 0).count();
            assert!(dirty > 0, "n = {n}: the control left no dirt to find");
            let (got, _) = product(s, &p, &q);
            assert_ne!(got, want, "n = {n}: P Q over unzeroed padding must differ");
            println!(
                "MEASURE softmax short: negative control n = {n}: {dirty} padding datums not \
                 zero, P Q wrong"
            );
            for t in [scores, qx, p_old, q_old, p, q] {
                s.free(t).unwrap();
            }
        }
    });
}

/// The row limit's rows: a tile row's live rows 1 to 33 (a ragged last tile row) at
/// columns 2 to 64, ordinary values and the special patterns.
const LIVE_ROWS: [(usize, usize, usize); 14] = [
    (1, 2, 0),
    (2, 31, 1),
    (3, 32, 0),
    (4, 64, 2),
    (5, 17, 3),
    (17, 32, 4),
    (32, 31, 5),
    (33, 64, 6),
    (1, 32, 7),
    (2, 3, 6),
    (3, 9, 5),
    (5, 40, 0),
    (8, 64, 1),
    (28, 2, 7),
];

/// The row limit: the programs built for a tile row's live rows (one 4-row group, where it has 1 to 4)
/// give the composition's bits and zero padding, as the whole-tile programs do.
#[test]
fn row_limited_programs_are_the_composition() {
    with_session(|s| {
        for (case, &(rows, cols, first)) in SHAPES.iter().chain(&LIVE_ROWS).enumerate() {
            let what = format!("[{rows}, {cols}] from pattern {first}, rows limited");
            let v = matrix(rows, cols, first, 41 + case as u64);
            let x = s.upload(&v, rows, cols).unwrap();
            prime(s, cols);
            let want = composed(s, &x);
            let want_v = s.download(&want).unwrap();
            prime(s, cols);
            let got = s.softmax_short(&x, None).unwrap();
            let got_v = s.download(&got).unwrap();
            assert_eq!(
                bits(&got_v),
                bits(&want_v),
                "{what}: the composition's bits"
            );
            let pad = padding(s, &got);
            assert!(
                pad.iter().all(|p| p.to_bits() == 0),
                "{what}: every padding datum +0.0 ({} of {} not)",
                pad.iter().filter(|p| p.to_bits() != 0).count(),
                pad.len()
            );
            println!("MEASURE softmax short: {what}: bit for bit the composition, padding zero");
            for t in [x, want, got] {
                s.free(t).unwrap();
            }
        }
    });
}

/// The negative control of the row limit: the probe takes tile rows of 5 to 8 live rows at one
/// 4-row group, one group fewer than their live rows, which leaves the last live rows as `Dst`
/// held them (NaN, primed); the bits must catch it.
#[test]
fn negative_control_one_group_short_is_caught() {
    with_session(|s| {
        tensor::probe_softmax_short_rows_short(true);
        for &(rows, cols) in &[(5usize, 17usize), (8, 32), (6, 40), (37, 64)] {
            let v = ordinary(rows, cols, 77 + rows as u64);
            let x = s.upload(&v, rows, cols).unwrap();
            prime(s, cols);
            let want = composed(s, &x);
            let want_v = s.download(&want).unwrap();
            prime(s, cols);
            let got = s.softmax_short(&x, None).unwrap();
            let got_v = s.download(&got).unwrap();
            let wrong = bits(&got_v)
                .iter()
                .zip(bits(&want_v))
                .filter(|(a, b)| **a != *b)
                .count();
            assert!(wrong > 0, "[{rows}, {cols}]: one group short must differ");
            println!(
                "MEASURE softmax short: negative control [{rows}, {cols}]: one group short, \
                 {wrong} of {} data wrong",
                want_v.len()
            );
            for t in [x, want, got] {
                s.free(t).unwrap();
            }
        }
        tensor::probe_softmax_short_rows_short(false);
    });
}

/// The scales: Inkling 2 Mini's `h^-0.5` (`h` = 2304, as `f64` rounded to `f32`, as
/// `float_mul_scalar` converts it), 1, `h^-0.5` at `h` = 1024, a negative one and a small one.
const SCALES: [f32; 5] = [0.020_833_334, 1.0, 0.031_25, -1.75, 3.0e-3];

/// `x * scale` as the separate op (`float_mul_scalar`'s `MUL_SCALAR`), then [`composed`].
fn scaled_composed(s: &mut Session<LibTtsim<'_>>, x: &DramTensor, scale: f32) -> DramTensor {
    let scaled = s
        .eltwise(
            Eltwise {
                kind: tt_kernels::kind::MUL_SCALAR,
                scalar: scale,
                scalar2: 0.0,
            },
            x,
            None,
        )
        .unwrap();
    let p = composed(s, &scaled);
    s.free(scaled).unwrap();
    p
}

/// The scale: `softmax_short(x, Some(scale))` is `MUL_SCALAR` then the composition, bit
/// for bit, its padding zero, the row limit where it applies; and the scale is applied
/// (the result differs from the unscaled one's on ordinary rows).
#[test]
fn the_scale_is_the_separate_product_then_the_composition() {
    with_session(|s| {
        for (case, &(rows, cols, first)) in SHAPES.iter().chain(&LIVE_ROWS).enumerate() {
            let scale = SCALES[case % SCALES.len()];
            let what = format!("[{rows}, {cols}] from pattern {first}, scale {scale:e}");
            let v = matrix(rows, cols, first, 53 + case as u64);
            let x = s.upload(&v, rows, cols).unwrap();
            prime(s, cols);
            let want = scaled_composed(s, &x, scale);
            let want_v = s.download(&want).unwrap();
            prime(s, cols);
            let got = s.softmax_short(&x, Some(scale)).unwrap();
            let got_v = s.download(&got).unwrap();
            assert_eq!(
                bits(&got_v),
                bits(&want_v),
                "{what}: the separate product's and the composition's bits"
            );
            assert_eq!(got.pad(), Pad::Zero, "{what}: claims zero padding");
            let pad = padding(s, &got);
            assert!(
                pad.iter().all(|p| p.to_bits() == 0),
                "{what}: every padding datum +0.0 ({} of {} not)",
                pad.iter().filter(|p| p.to_bits() != 0).count(),
                pad.len()
            );
            println!("MEASURE softmax short: {what}: bit for bit, padding zero");
            for t in [x, want, got] {
                s.free(t).unwrap();
            }
        }
        // The scale is there: a missing one would be caught.
        let (rows, cols) = (3, 17);
        let x = s.upload(&ordinary(rows, cols, 5), rows, cols).unwrap();
        let plain = s.softmax_short(&x, None).unwrap();
        let scaled = s.softmax_short(&x, Some(SCALES[0])).unwrap();
        let (p, q) = (s.download(&plain).unwrap(), s.download(&scaled).unwrap());
        assert_ne!(bits(&p), bits(&q), "the scale changes the result");
        for t in [x, plain, scaled] {
            s.free(t).unwrap();
        }
    });
}

// Through Burn: eagerly on `TtBackend`, and traced on `Tt`.

fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
}

/// A file the forked children write and the test reads, named by the test's own process.
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step321_{name}_{parent}.bin"))
}

fn save(name: &str, rows: &[Vec<u32>]) {
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|r| {
            (r.len() as u32)
                .to_le_bytes()
                .into_iter()
                .chain(r.iter().flat_map(|w| w.to_le_bytes()))
        })
        .collect();
    std::fs::write(saved(name), bytes).unwrap();
}

fn load(name: &str) -> Vec<Vec<u32>> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    let words: Vec<u32> = b
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut rows = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let n = words[at] as usize;
        rows.push(words[at + 1..at + 1 + n].to_vec());
        at += 1 + n;
    }
    rows
}

/// The eager softmaxes: a residual mix's `[1, 1, 1, n]` scores (the last dimension, rank 4),
/// a `[5, 200]` matrix, and a router's `[4, 256]` logits.
fn eager_cases<B: burn::tensor::backend::Backend>(d: &B::Device) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for n in [3usize, 9, 31] {
        let x = Tensor::<B, 4>::from_data(TensorData::new(matrix(1, n, n, 40), [1, 1, 1, n]), d);
        out.push(bits(
            &activation::softmax(x, 3)
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        ));
    }
    for (r, c, first) in [(5, 200, 0), (4, 256, 3)] {
        let x = Tensor::<B, 2>::from_data(TensorData::new(matrix(r, c, first, 50), [r, c]), d);
        out.push(bits(
            &activation::softmax(x, 1)
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        ));
    }
    out
}

/// The device server's jobs charged to the one op (`tt_softmax`, a report part), counted once
/// their results were read.
fn short_jobs() -> u64 {
    burn_tt::server_report()
        .iter()
        .filter(|s| s.op == "tt_softmax")
        .map(|s| s.jobs)
        .sum()
}

#[test]
fn eager_softmax_is_the_knob_off_and_within_flex() {
    let _ = saved("");
    tt_tests::burn_device::with_device(device_config(), |d| {
        burn_tt::set_softmax_short(false);
        burn_tt::server_report_reset();
        save("eager_off", &eager_cases::<burn_tt::TtBackend>(&d));
        assert_eq!(short_jobs(), 0, "the knob off runs no short-row softmax");
    });
    let off = load("eager_off");
    tt_tests::burn_device::with_device(device_config(), |d| {
        burn_tt::set_softmax_short(true);
        burn_tt::server_report_reset();
        let on = eager_cases::<burn_tt::TtBackend>(&d);
        assert_eq!(
            on, off,
            "TtBackend: the knob on is the knob off, bit for bit"
        );
        assert_eq!(short_jobs(), 5, "every eager softmax ran as one op");
        // burn-flex: step32's derived bound (the SFPU's `exp` twice, the sum's order, the
        // division's ulp, and Flex's own), on ordinary rows.
        const U: f64 = 1.0 / 16_777_216.0;
        for (r, c) in [(1usize, 5usize), (1, 31), (6, 130)] {
            let v = ordinary(r, c, (r * c) as u64);
            let t =
                Tensor::<burn_tt::TtBackend, 2>::from_data(TensorData::new(v.clone(), [r, c]), &d);
            let f = Tensor::<Flex, 2>::from_data(TensorData::new(v, [r, c]), &FlexDevice);
            let got = activation::softmax(t, 1)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let want = activation::softmax(f, 1)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let n = c as f64;
            let bound =
                2.0 * EXP_BOUND + (n - 1.0) * U + 2.0 * U + 2.0 * 2.0 * U + (n - 1.0) * U + 2.0 * U;
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| {
                    (*g as f64 - *w as f64).abs() / (*w as f64).abs().max(f32::MIN_POSITIVE as f64)
                })
                .fold(0.0f64, f64::max);
            assert!(
                worst <= bound,
                "[{r}, {c}]: {worst:e} > {bound:e} against Flex"
            );
            println!("MEASURE softmax short: [{r}, {c}] against Flex: worst {worst:.2e} (bound {bound:.2e})");
        }
    });
}

const H: usize = 1024;

fn param<B: burn::tensor::backend::Backend, const D: usize>(
    seed: u64,
    shape: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(tt_tests::tp::fractions(seed, n), shape), d)
}

/// The residual mix over `n` states made in the step (`x` scaled), with a constant query.
fn mix<B: burn::tensor::backend::Backend>(
    n: usize,
    x: Tensor<B, 3>,
    d: &B::Device,
) -> Tensor<B, 3> {
    let query = param::<B, 2>(110, [1, H], d);
    let mut states: Vec<_> = (0..n - 1)
        .map(|j| x.clone() * param::<B, 1>(100 + j as u64, [H], d).unsqueeze())
        .collect();
    states.push(x);
    tt_models::inkling::attention_residual(query, &states).remove(0)
}

/// A router's softmax over its experts' logits (`tt_models::moe::softmax_routing`'s first step),
/// `x` `[1, 1, H]` projected to `experts`.
fn router<B: burn::tensor::backend::Backend>(
    experts: usize,
    x: Tensor<B, 3>,
    d: &B::Device,
) -> Tensor<B, 3> {
    let w = param::<B, 2>(120, [H, experts], d);
    let logits = x.reshape([1, H]).matmul(w);
    activation::softmax(logits, 1).reshape([1, 1, experts])
}

fn eager_bits<B: burn::tensor::backend::Backend>(y: Tensor<B, 3>) -> Vec<u32> {
    bits(&y.into_data().to_vec::<f32>().unwrap())
}

/// `f` captured on `Tt`: its bits, and each entry's description.
fn traced(
    d: &burn_tt::TtDevice,
    f: impl Fn(Tensor<burn_tt::Tt, 3>) -> Tensor<burn_tt::Tt, 3>,
) -> (Vec<u32>, Vec<String>) {
    type B = burn_tt::Tt;
    let x = param::<B, 3>(150, [1, 1, H], d);
    // Run eagerly first: the parameters resident before the capture, as a loaded model's.
    let _ = eager_bits(f(x.clone()));
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        vec![burn_tt::resolve_float_tensor(
            &f(x.clone()).into_primitive().tensor(),
        )]
    })
    .unwrap();
    let entries = trace
        .ops()
        .unwrap()
        .iter()
        .map(|o| {
            let parts: Vec<&str> = o.desc.parts.iter().map(|p| p.name).collect();
            let name = if parts.is_empty() {
                o.desc.name.to_string()
            } else {
                parts.join("+")
            };
            format!("{} [{name}]", o.what)
        })
        .collect();
    (bits(out[0].as_f32().unwrap()), entries)
}

/// Padding refills (`fill-pad list` transfers), alone or merged into another entry.
fn refills(entries: &[String]) -> usize {
    entries.iter().map(|w| w.matches("fill-pad").count()).sum()
}

/// Kernels in the trace's entries: what the one op saves inside an entry (`what` lists each
/// part's list or kernel).
fn parts(entries: &[String]) -> usize {
    entries.iter().map(|w| w.matches(" + ").count() + 1).sum()
}

#[derive(Clone, Copy, Debug)]
enum Toy {
    Mix(usize),
    Router(usize),
}

impl Toy {
    fn run<B: burn::tensor::backend::Backend>(
        self,
        x: Tensor<B, 3>,
        d: &B::Device,
    ) -> Tensor<B, 3> {
        match self {
            Toy::Mix(n) => mix(n, x, d),
            Toy::Router(e) => router(e, x, d),
        }
    }
}

#[test]
fn traced_softmaxes_fuse_bit_for_bit() {
    let _ = saved("");
    for toy in [
        Toy::Mix(2),
        Toy::Mix(3),
        Toy::Mix(5),
        Toy::Router(32),
        Toy::Router(256),
    ] {
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_softmax_short(false);
            let (got, entries) = traced(&d, |x| toy.run(x, &d));
            for w in &entries {
                println!("  off {w}");
            }
            save(
                "traced_off",
                &[
                    got,
                    vec![
                        entries.len() as u32,
                        refills(&entries) as u32,
                        parts(&entries) as u32,
                    ],
                ],
            );
        });
        let off = load("traced_off");
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_softmax_short(true);
            burn_tt::reset_fusion_counters();
            let want = {
                type B = burn_tt::TtBackend;
                eager_bits(toy.run(param::<B, 3>(150, [1, 1, H], &d), &d))
            };
            assert!(want.iter().any(|&w| w != 0), "{toy:?}: a result");
            let (got, entries) = traced(&d, |x| toy.run(x, &d));
            for w in &entries {
                println!("  on  {w}");
            }
            let fused = burn_tt::fused_count("tt_softmax");
            let (old_entries, old_refills, old_parts) =
                (off[1][0] as usize, off[1][1] as usize, off[1][2] as usize);
            println!(
                "MEASURE softmax short: {toy:?}: {} entries traced ({old_entries} knob off), {} \
                 padding refills ({old_refills}), {} parts ({old_parts}); tt_softmax ran {fused} \
                 times; bit for bit TtBackend and the knob off",
                entries.len(),
                refills(&entries),
                parts(&entries)
            );
            assert_eq!(got, want, "{toy:?}: Tt traced against TtBackend");
            assert_eq!(off[0], want, "{toy:?}: Tt traced, knob off");
            assert!(
                fused > 0,
                "{toy:?}: the fusion stream's softmax pattern ran"
            );
            assert!(entries.len() <= old_entries, "{toy:?}: no more entries");
            assert!(parts(&entries) < old_parts, "{toy:?}: fewer parts");
            if let Toy::Mix(n) = toy {
                assert_eq!(
                    refills(&entries) + 1,
                    old_refills,
                    "n = {n}: P's refill before P S gone: {entries:?}"
                );
                // `SCALED_SOFTMAX` takes the scores' scale into the one op, so no
                // element-wise part (the scale's gather) precedes the softmax's row gather.
                assert!(
                    !entries
                        .iter()
                        .any(|w| w.contains("sfpu gather + softmax row gather")),
                    "n = {n}: the scale joined into the softmax: {entries:?}"
                );
            }
        });
    }
}

// On two cards: `TpEngine::softmax_short` (a row op; replicated here, as the mix's scores are).

/// `bh_x2`'s two links, card 0 at `a` (`step291`).
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

type Tp<'a> = burn_tt::tp::TpEngine<LibTtsim<'a>>;

fn with_engine(f: impl FnOnce(&mut Tp<'_>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = tt_device::Device::open(t).unwrap();
                let mut s = Session::open(
                    dev,
                    tt_firmware_images::ROLES,
                    TileChoice::Count(12),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let sessions = sessions.try_into().ok().unwrap();
        let t = |x| tt_isa::eth::Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| tt_kernels::link::Link { a: t(a), b: t(b) });
        let mesh =
            tt_kernels::mesh::Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap();
        let mut engine = burn_tt::tp::TpEngine::new(
            mesh,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
            1024,
        )
        .unwrap();
        f(&mut engine);
    }) {
        panic!("{e}");
    }
}

#[test]
fn two_cards_run_it_as_the_composition() {
    use burn_tt::engine::{BufferOps, EltwiseOps, ReduceOps};
    with_engine(|e| {
        for (rows, cols, first) in [(1usize, 5usize, 0usize), (1, 17, 2), (3, 70, 5)] {
            let x = e
                .upload(&matrix(rows, cols, first, 90), rows, cols)
                .unwrap();
            let max = e
                .reduce(x, ReduceOp::Max, Axis::Cols, None, false)
                .unwrap()
                .0;
            let ex = e
                .eltwise_op(op(kind_sfpu::SUB_EXP), x, Some(max), None)
                .unwrap()
                .0;
            let sum = e
                .reduce(ex, ReduceOp::Sum, Axis::Cols, None, false)
                .unwrap()
                .0;
            let want = e
                .eltwise_op(op(kind_sfpu::DIV), ex, Some(sum), None)
                .unwrap()
                .0;
            let got = e.softmax_short(x, None).unwrap().0;
            let (w, g) = (e.download(want).unwrap(), e.download(got).unwrap());
            assert_eq!(
                bits(&g),
                bits(&w),
                "[{rows}, {cols}]: two cards, the composition's bits"
            );
            println!(
                "MEASURE softmax short: two cards [{rows}, {cols}]: bit for bit the composition"
            );
            for b in [x, max, ex, sum, want, got] {
                e.free(b);
            }
            // With a scale: `MUL_SCALAR` then the composition.
            let scale = SCALES[0];
            let x = e
                .upload(&matrix(rows, cols, first, 91), rows, cols)
                .unwrap();
            let mul = Eltwise {
                kind: tt_kernels::kind::MUL_SCALAR,
                scalar: scale,
                scalar2: 0.0,
            };
            let xs = e.eltwise_op(mul, x, None, None).unwrap().0;
            let max = e
                .reduce(xs, ReduceOp::Max, Axis::Cols, None, false)
                .unwrap()
                .0;
            let ex = e
                .eltwise_op(op(kind_sfpu::SUB_EXP), xs, Some(max), None)
                .unwrap()
                .0;
            let sum = e
                .reduce(ex, ReduceOp::Sum, Axis::Cols, None, false)
                .unwrap()
                .0;
            let want = e
                .eltwise_op(op(kind_sfpu::DIV), ex, Some(sum), None)
                .unwrap()
                .0;
            let got = e.softmax_short(x, Some(scale)).unwrap().0;
            let (w, g) = (e.download(want).unwrap(), e.download(got).unwrap());
            assert_eq!(
                bits(&g),
                bits(&w),
                "[{rows}, {cols}]: two cards, scaled, the separate ops' bits"
            );
            println!(
                "MEASURE softmax short: two cards [{rows}, {cols}] scaled: bit for bit the \
                 separate ops"
            );
            for b in [x, xs, max, ex, sum, want, got] {
                e.free(b);
            }
        }
    });
}

// Program footprint: what the one op leaves resident in each unit's program cache.

/// The distinct programs (by content hash) each unit's cache placed while `f` ran, and their
/// bytes (a cache slot is 16-byte aligned).
fn programs_placed(
    s: &mut Session<LibTtsim<'_>>,
    f: impl FnOnce(&mut Session<LibTtsim<'_>>),
) -> Vec<std::collections::BTreeMap<u64, u64>> {
    use tt_kernels::program_cache::Event;
    let _ = s.take_program_log();
    s.set_program_log(true);
    f(s);
    // Taken before logging stops: stopping drops what was recorded.
    let log = s.take_program_log();
    s.set_program_log(false);
    log.into_iter()
        .map(|events| {
            events
                .into_iter()
                .filter_map(|e| match e {
                    Event::Place { hash, words, .. } => {
                        Some((hash, (words as u64 * 4).next_multiple_of(16)))
                    }
                    _ => None,
                })
                .collect()
        })
        .collect()
}

/// The residual mixes' softmax shapes in a step and a chunk: `[t q, n]`, `t` 1 or 8 positions,
/// `q` 1 or 2 queries, over 2 to 12 states; and a router's `[t, 256]`. A program built for each
/// shape would add 46 programs to the one op's count.
fn footprint_shapes() -> Vec<(usize, usize)> {
    shapes_of_rows([1, 2, 8, 16])
}

/// The same columns at other live rows of the same classes (a tile row of one 4-row group, which
/// the row limit takes, and one of more rows, which runs whole tiles): a second pass that may place
/// no program the first did not.
fn footprint_shapes_again() -> Vec<(usize, usize)> {
    shapes_of_rows([3, 4, 13, 24])
}

fn shapes_of_rows(rows: [usize; 4]) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for r in rows {
        for n in 2..=12 {
            v.push((r, n));
        }
    }
    v.extend([(rows[0], 256), (rows[2], 256)]);
    v
}

/// No program a shape (a zeroing program a shape filled a unit's program cache on the card, run
/// `1796861221`): a second pass over other live rows of the same classes and the same columns
/// places no program the first pass did not; and over the units each runs on, the one op keeps no
/// more programs, nor bytes, than the composition. (The row-limited element-wise programs,
/// a fixed set a kind and tile width, put more on the one op's unit than the composition puts on
/// that unit, which spreads over eight: the model's space report is the per-unit gate, the
/// fullest unit 217,504 of 245,760 bytes at `1797182242`.)
#[test]
fn the_one_op_keeps_no_program_a_shape() {
    with_session(|s| {
        let upload = |s: &mut Session<LibTtsim<'_>>, shapes: &[(usize, usize)], seed: u64| {
            shapes
                .iter()
                .enumerate()
                .map(|(k, &(r, c))| s.upload(&ordinary(r, c, seed + k as u64), r, c).unwrap())
                .collect::<Vec<DramTensor>>()
        };
        let inputs = upload(s, &footprint_shapes(), 500);
        let again = upload(s, &footprint_shapes_again(), 700);
        let composed_set = programs_placed(s, |s| {
            for x in &inputs {
                let p = composed(s, x);
                s.download(&p).unwrap();
                s.free(p).unwrap();
            }
        });
        let one_pass = |s: &mut Session<LibTtsim<'_>>, xs: &[DramTensor]| {
            programs_placed(s, |s| {
                for x in xs {
                    let p = s.softmax_short(x, None).unwrap();
                    s.download(&p).unwrap();
                    s.free(p).unwrap();
                }
            })
        };
        let one_set = one_pass(s, &inputs);
        let again_set = one_pass(s, &again);
        let (mut c_all, mut o_all) = ((0usize, 0u64), (0usize, 0u64));
        for (u, (c, o)) in composed_set.iter().zip(&one_set).enumerate() {
            let (cb, ob): (u64, u64) = (c.values().sum(), o.values().sum());
            c_all = (c_all.0 + c.len(), c_all.1 + cb);
            o_all = (o_all.0 + o.len(), o_all.1 + ob);
            if cb + ob == 0 {
                continue;
            }
            let shared = o.keys().filter(|h| c.contains_key(h)).count();
            println!(
                "MEASURE softmax short: unit {u}: the composition {} programs, {cb} bytes; the one \
                 op {} programs, {ob} bytes ({shared} of them the composition's)",
                c.len(),
                o.len()
            );
        }
        println!(
            "MEASURE softmax short: all units: the composition {} programs, {} bytes; the one op \
             {} programs, {} bytes",
            c_all.0, c_all.1, o_all.0, o_all.1
        );
        assert!(
            o_all.0 <= c_all.0 && o_all.1 <= c_all.1,
            "the one op keeps {o_all:?} (programs, bytes) against the composition's {c_all:?}"
        );
        for (u, (first, second)) in one_set.iter().zip(&again_set).enumerate() {
            let new: Vec<_> = second.keys().filter(|h| !first.contains_key(h)).collect();
            println!(
                "MEASURE softmax short: unit {u}: other live rows placed {} programs, {} new",
                second.len(),
                new.len()
            );
            assert!(
                new.is_empty(),
                "unit {u}: other live rows of the same classes placed {} new programs: a program \
                 a shape?",
                new.len()
            );
        }
        for x in inputs.into_iter().chain(again) {
            s.free(x).unwrap();
        }
    });
}
