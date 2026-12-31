//! (`docs/learnings/performance-log.md`) **A one-row product's transposed `B` read a channel's
//! run a request** (`tt_kernels::tensor::channel_runs`, on by default; the gates compare it with a tile a
//! request through `tensor::set_channel_runs`). Inkling's residual mix scores its states as `q S^T`, `q` one row
//! and `S` `[n, 2304]` FP32, on one unit: 72 tiles a request, each held to ~0.24 us by the weight
//! stream's two reads in flight, 18.7 us of the mix's entry on the card. `S` is interleaved, so
//! each of its `n` channels holds every `n`th tile of the row in consecutive slots: the row is `n`
//! runs, which the gather reads in pieces of up to 16 KiB as it reads a weight laid by column
//! (`record::BSpan`), while the kernel names the same pairs in the same `K` order at the runs'
//! slots.
//!
//! The claims, on ttsim (eight units, eight channels):
//! - **Bit for bit the tile reads** (ADR 0005): `q S^T` over `S` of 1 to 32 rows, `K` of 8 to 128
//!   tiles (a ragged `K` among them), values holding NaN, both infinities, subnormals, signed zeros
//!   and extremes, equals the knob off datum for datum, and its gathers read by runs (counted);
//!   where `K` is not a whole number of runs (33 tiles) nothing changes.
//! - **Through Burn:** Inkling's residual mix over 3 and 5 states traced on `Tt` equals the knob
//!   off and eager `TtBackend` bit for bit, its scores read by runs; the scores eagerly equal the
//!   knob off and are within step68's derived TF32 bound of burn-flex.
//! - **Stored formats:** the same of a BF16 `S`, beside an FP32 `q` and a BF16 one: the gather names
//!   each operand's format, and keeps `q`'s.
//! - **Its programs:** over the mix's shapes (2 to 32 states), each unit's program cache keeps no
//!   more distinct programs with the knob on than off (the run length is the product's shape, not
//!   a program's), and at most 256 bytes more: the scores' unpack sets its bases once a run of
//!   evenly spaced pairs, 9 runs for 72 tiles against a packed `A`'s 5 (measured: one program
//!   864 -> 1,088 bytes).
//! - **Negative control:** the gathers read by runs while the kernel names `B` in `K` order
//!   (`tensor::probe_channel_runs_unpermuted`): the product is wrong.

#![cfg(not(feature = "silicon"))]

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::Operand;
use tt_kernels::tensor::{self, DramTensor};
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

/// A file the forked children write and the test reads, named by the test's own process.
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step322_{name}_{parent}.bin"))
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

/// `n` values from `seed`: ordinary fractions of both signs, with every `special`th datum (0:
/// none) one of NaN, both infinities, subnormals, signed zeros and extremes.
fn values(n: usize, seed: u64, special: usize) -> Vec<f32> {
    const SPECIALS: [f32; 10] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e-40,
        -3.0e-39,
        0.0,
        -0.0,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
    ];
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if special != 0 && i % special == special - 1 {
                return SPECIALS[(i / special) % SPECIALS.len()];
            }
            ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

/// `q S^T` on the session: `q` `[1, k]`, `S` `[rows, k]`, the residual mix's scores' product.
fn scores(s: &mut Session<LibTtsim<'_>>, q: &DramTensor, st: &DramTensor) -> Vec<u32> {
    let route = SrcRoute::edges(q.format(), st.format()).unwrap();
    let y = s
        .matmul_dram(
            q,
            Operand::transposed(st),
            (route, Fidelity::HiFi4),
            1 << 40,
        )
        .unwrap();
    let v = s.download(&y).unwrap();
    s.free(y).unwrap();
    bits(&v)
}

/// `(k, rows of S, specials every, read by runs)`: the mix's 2304-wide states over 1 to 32 of
/// them and a shorter row (32 tiles, four a channel), read by runs; and four read a tile as before:
/// 8 tiles and a ragged `K` (whose `A` is not packed: `Session` packs a row of whole tiles from
/// `PACKED_A_K_TILES` on, and only a packed `A` leaves the gather `B` alone), 33 tiles (not whole
/// runs) and 128 tiles (`K` streamed in chunks, not whole in `Dst`).
const CASES: [(usize, usize, usize, bool); 9] = [
    (2304, 31, 0, true),
    (2304, 1, 7, true),
    (2304, 32, 13, true),
    (1024, 5, 5, true),
    (2304, 17, 1, true),
    (256, 3, 3, false),
    (2300, 9, 11, false),
    (1056, 4, 9, false),
    (4096, 2, 0, false),
];

/// Each case's product under the knob as it is, and the gathers read by runs it built.
fn case_bits(s: &mut Session<LibTtsim<'_>>) -> Vec<(Vec<u32>, u64)> {
    CASES
        .iter()
        .enumerate()
        .map(|(c, &(k, rows, special, _))| {
            let q = s.upload(&values(k, 10 + c as u64, special), 1, k).unwrap();
            let st = s
                .upload(&values(rows * k, 20 + c as u64, special), rows, k)
                .unwrap();
            let before = tensor::channel_run_gathers();
            let got = scores(s, &q, &st);
            let runs = tensor::channel_run_gathers() - before;
            s.free(q).unwrap();
            s.free(st).unwrap();
            (got, runs)
        })
        .collect()
}

#[test]
fn the_runs_are_the_tile_reads_bit_for_bit() {
    let _ = saved("");
    with_session(|s| {
        tensor::set_channel_runs(false);
        let off = case_bits(s);
        assert!(
            off.iter().all(|(_, r)| *r == 0),
            "the knob off reads no runs"
        );
        save(
            "cases_off",
            &off.into_iter().map(|(b, _)| b).collect::<Vec<_>>(),
        );
    });
    let off = load("cases_off");
    with_session(|s| {
        tensor::set_channel_runs(true);
        let on = case_bits(s);
        for ((&(k, rows, special, whole), (got, runs)), want) in CASES.iter().zip(&on).zip(&off) {
            let kt = k.div_ceil(32);
            println!(
                "MEASURE channel runs: [1, {k}] @ [{rows}, {k}]^T (specials every {special}): {runs} \
                 gathers by runs; bit for bit the knob off"
            );
            assert!(got.iter().any(|&w| w != 0), "k {k}, rows {rows}: a result");
            assert_eq!(got, want, "k {k}, rows {rows}: the knob on is the knob off");
            match whole {
                true => assert!(*runs > 0, "k {k} ({kt} tiles): read by runs"),
                false => assert_eq!(*runs, 0, "k {k} ({kt} tiles): read a tile"),
            }
        }
    });
}

#[test]
fn runs_of_bf16_states_are_the_tile_reads_bit_for_bit() {
    let (k, rows) = (2304, 9);
    with_session(|s| {
        // Stored on the host: ttsim packs no BF16 ("BF16 late narrowing", ttsim-divergence.md).
        let half = |n, seed| -> Vec<u16> {
            let v = bits(&values(n, seed, 0));
            v.iter().map(|w| (w >> 16) as u16).collect()
        };
        // Interleaved, as a result is: a weight's columns are not read by runs.
        s.set_column_weights(false).unwrap();
        let wide = s.upload(&values(k, 3, 0), 1, k).unwrap();
        let narrow = s.upload_bf16_weight(&half(k, 3), 1, k).unwrap();
        let st = half(rows * k, 4);
        let st = s.upload_bf16_weight(&st, rows, k).unwrap();
        for q in [&wide, &narrow] {
            tensor::set_channel_runs(false);
            let want = scores(s, q, &st);
            tensor::set_channel_runs(true);
            let before = tensor::channel_run_gathers();
            let got = scores(s, q, &st);
            let runs = tensor::channel_run_gathers() - before;
            println!(
                "MEASURE channel runs: {:?} q, BF16 S: {runs} gathers by runs",
                q.format()
            );
            assert!(runs > 0, "{:?} q: read by runs", q.format());
            assert!(got.iter().any(|&w| w != 0), "{:?} q: a result", q.format());
            assert_eq!(got, want, "{:?} q: the knob on is the knob off", q.format());
        }
    });
}

#[test]
fn negative_control_pairs_in_k_order_over_runs_are_wrong() {
    let _ = saved("");
    let (k, rows) = (2304, 31);
    with_session(|s| {
        let q = s.upload(&values(k, 1, 0), 1, k).unwrap();
        let st = s.upload(&values(rows * k, 2, 0), rows, k).unwrap();
        tensor::set_channel_runs(false);
        let want = scores(s, &q, &st);
        tensor::set_channel_runs(true);
        tensor::probe_channel_runs_unpermuted(true);
        let before = tensor::channel_run_gathers();
        let got = scores(s, &q, &st);
        tensor::probe_channel_runs_unpermuted(false);
        assert!(
            tensor::channel_run_gathers() > before,
            "the control's gathers read by runs"
        );
        let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        println!("MEASURE channel runs: control: {differ} of {rows} scores differ");
        assert!(
            differ > 0,
            "the kernel's pairs in K order over runs must misread B"
        );
        // And the real thing, after the control, in the same process: the programs differ.
        let fixed = scores(s, &q, &st);
        assert_eq!(fixed, want, "the knob on, unprobed, is the knob off");
    });
}

// Through Burn: Inkling's residual mix traced on `Tt`, and its scores eagerly.

fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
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

fn eager_bits<B: burn::tensor::backend::Backend, const D: usize>(y: Tensor<B, D>) -> Vec<u32> {
    bits(&y.into_data().to_vec::<f32>().unwrap())
}

/// `f` captured on `Tt`: its bits, and its entries.
fn traced(
    d: &burn_tt::TtDevice,
    f: impl Fn(Tensor<burn_tt::Tt, 3>) -> Tensor<burn_tt::Tt, 3>,
) -> (Vec<u32>, usize) {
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
    let entries = trace.ops().unwrap().len();
    (bits(out[0].as_f32().unwrap()), entries)
}

#[test]
fn traced_mixes_read_by_runs_bit_for_bit() {
    let _ = saved("");
    for n in [3usize, 5] {
        tt_tests::burn_device::with_device(device_config(), |d| {
            tensor::set_channel_runs(false);
            let (got, entries) = traced(&d, |x| mix(n, x, &d));
            save("traced_off", &[got, vec![entries as u32]]);
        });
        let off = load("traced_off");
        tt_tests::burn_device::with_device(device_config(), |d| {
            tensor::set_channel_runs(true);
            let want = {
                type B = burn_tt::TtBackend;
                eager_bits(mix(n, param::<B, 3>(150, [1, 1, H], &d), &d))
            };
            assert!(want.iter().any(|&w| w != 0), "n = {n}: a result");
            let before = tensor::channel_run_gathers();
            let (got, entries) = traced(&d, |x| mix(n, x, &d));
            let runs = tensor::channel_run_gathers() - before;
            println!(
                "MEASURE channel runs: mix over {n} states: {entries} entries traced ({} knob \
                 off); {runs} gathers by runs; bit for bit TtBackend and the knob off",
                off[1][0]
            );
            assert_eq!(got, want, "n = {n}: Tt traced against TtBackend");
            assert_eq!(off[0], want, "n = {n}: Tt traced, knob off");
            assert!(runs > 0, "n = {n}: the scores read by runs");
            assert_eq!(entries, off[1][0] as usize, "n = {n}: the same entries");
        });
    }
}

/// The scores `q S^T` eagerly on `TtBackend` for `S` of `rows` states.
fn eager_scores<B: burn::tensor::backend::Backend>(
    rows: usize,
    k: usize,
    d: &B::Device,
) -> Tensor<B, 2> {
    let q = Tensor::<B, 2>::from_data(TensorData::new(values(k, 30, 0), [1, k]), d);
    let st = Tensor::<B, 2>::from_data(TensorData::new(values(rows * k, 31, 0), [rows, k]), d);
    q.matmul(st.transpose())
}

#[test]
fn eager_scores_are_the_knob_off_and_within_flex() {
    let _ = saved("");
    const K: usize = 2304;
    const ROWS: [usize; 3] = [3, 17, 31];
    tt_tests::burn_device::with_device(device_config(), |d| {
        tensor::set_channel_runs(false);
        let off: Vec<Vec<u32>> = ROWS
            .iter()
            .map(|&r| eager_bits(eager_scores::<burn_tt::TtBackend>(r, K, &d)))
            .collect();
        save("eager_off", &off);
    });
    let off = load("eager_off");
    tt_tests::burn_device::with_device(device_config(), |d| {
        tensor::set_channel_runs(true);
        for (&rows, want) in ROWS.iter().zip(&off) {
            let before = tensor::channel_run_gathers();
            let got = eager_bits(eager_scores::<burn_tt::TtBackend>(rows, K, &d));
            assert!(
                tensor::channel_run_gathers() > before,
                "rows {rows}: read by runs"
            );
            assert_eq!(&got, want, "rows {rows}: the knob on is the knob off");
            let flex = eager_scores::<Flex>(rows, K, &FlexDevice)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            // Step68's derived bound: TF32 input truncation < 2^-9 sum|ab|, each of the device's
            // four phase additions a term 2^-23 and each Flex addition 2^-24, gamma over all.
            let (q, st) = (values(K, 30, 0), values(rows * K, 31, 0));
            let device_gamma =
                (4 * K) as f64 * 2f64.powi(-23) / (1. - (4 * K) as f64 * 2f64.powi(-23));
            let flex_gamma = K as f64 * 2f64.powi(-24) / (1. - K as f64 * 2f64.powi(-24));
            let mut worst = 0.0f64;
            for (j, (&g, &w)) in got.iter().zip(&flex).enumerate() {
                let abs: f64 = (0..K)
                    .map(|i| (f64::from(q[i]) * f64::from(st[j * K + i])).abs())
                    .sum();
                let bound =
                    (2f64.powi(-9) + (1. + 2f64.powi(-9)) * device_gamma + flex_gamma) * abs;
                let err = (f64::from(f32::from_bits(g)) - f64::from(w)).abs();
                assert!(
                    err <= bound,
                    "rows {rows}, score {j}: {err:e} > {bound:e} against Flex"
                );
                worst = worst.max(err / bound);
            }
            println!(
                "MEASURE channel runs: eager [1, {K}] @ [{rows}, {K}]^T: bit for bit the knob off, \
                 worst {worst:.3} of the bound against Flex"
            );
        }
    });
}

// Program footprint: what the knob leaves resident in each unit's program cache.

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
                        Some((hash, (u64::from(words) * 4).next_multiple_of(16)))
                    }
                    _ => None,
                })
                .collect()
        })
        .collect()
}

/// What one program may grow by with the knob on: the scores' unpack steps a packed `A` and `B` by
/// GPR arithmetic in runs of evenly spaced pairs, setting both bases once a run
/// (`matmul::even_runs`). A packed `A`'s runs are a face's 16 rows; read by runs, `B`'s slots wrap
/// every `n` (8) pairs, so 72 tiles take 9 runs for 5: four more base settings of 14 words, 224
/// bytes, whatever the shape.
const GROWTH: u32 = 256;

/// Each unit's distinct programs and bytes over the mix's scores for 2 to 32 states, in a fresh
/// session (each configuration its own: a program the other left resident is not placed again).
fn footprint(on: bool) -> Vec<u32> {
    const K: usize = 2304;
    with_session(|s| {
        tensor::set_channel_runs(on);
        let q = s.upload(&values(K, 40, 0), 1, K).unwrap();
        let states: Vec<DramTensor> = (2..=32)
            .map(|n| s.upload(&values(n * K, 41 + n as u64, 0), n, K).unwrap())
            .collect();
        let placed = programs_placed(s, |s| {
            for st in &states {
                scores(s, &q, st);
            }
        });
        let words: Vec<u32> = placed
            .iter()
            .flat_map(|u| [u.len() as u32, u.values().sum::<u64>() as u32])
            .collect();
        save(if on { "footprint_on" } else { "footprint_off" }, &[words]);
    });
    load(if on { "footprint_on" } else { "footprint_off" }).remove(0)
}

#[test]
fn the_runs_keep_no_more_programs_than_the_tile_reads() {
    let _ = saved("");
    let (off, on) = (footprint(false), footprint(true));
    assert_eq!(off.len(), on.len());
    for (u, (o, n)) in off.chunks(2).zip(on.chunks(2)).enumerate() {
        if o[1] + n[1] == 0 {
            continue;
        }
        println!(
            "MEASURE channel runs: unit {u}: the knob off {} programs, {} bytes; on {} programs, {} \
             bytes",
            o[0], o[1], n[0], n[1]
        );
        assert!(
            n[0] <= o[0] && n[1] <= o[1] + GROWTH,
            "unit {u}: the knob on keeps {} programs, {} bytes, against {}, {}: a program a shape?",
            n[0],
            n[1],
            o[0],
            o[1]
        );
    }
}
