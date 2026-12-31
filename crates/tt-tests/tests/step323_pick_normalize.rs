//! (`docs/guide/mixture-of-experts.md`) **A router's picks and their normalisation as one op**
//! (`tt_kernels::tensor::pick_normalize_rows`, `Session::pick_normalize`; burn-tt routes to it
//! from `Tt`'s fusion stream, `fusion::chain::PICK_NORMALIZE` and `PICK_RENORMALIZE`, on by
//! default; the gates compare it with the separate ops through `burn_tt::set_pick_normalize`). Inkling's router picks its `k` experts' scores
//! (`x.gather(1, ids)`, `Session::pick_columns`: a transfer batch that zeroes its output with a
//! `FILL` and a 1,024-word copy), then sums them, adds `eps`, divides and scales: four more ops,
//! each a GDDR round trip. The one op picks into a tile where it lies in L1 (zeroing its padding
//! with one `FILL` of it) and runs the same four kernels there.
//!
//! The claims, on ttsim (eight units, NaN-primed slots and `Dst`):
//! - **Bit for bit the composition** (ADR 0005): for a decode row of 128 experts and `k` 8, rows
//!   of 2 to 16 picks, ragged columns, several tile rows with ragged rows, each with and without
//!   `eps` and `scale`, the result equals `Session::pick_columns`, `Session::reduce` (`Sum` over
//!   columns), `ADD_SCALAR`, `DIV` by its column and `MUL_SCALAR` run apart, datum for datum.
//!   Rows hold NaN, infinities, signed zeros, subnormals, all-zero picks (`0 / eps`, and `0 / 0`
//!   without it), sums that overflow, negative values and repeated indices.
//! - **Through Burn:** an Inkling-shaped router (`sigmoid`, the bias, `top_k_ids`, the gather,
//!   the sum, `eps`, the division, the scale) and a softmax router's renormalisation traced on
//!   `Tt` equal the knob off and `TtBackend` eagerly, bit for bit; the pattern ran, and the
//!   trace's parts fall (MEASURE).
//! - **On two cards** (`burn_tt::tp::TpEngine`, ttsim's two-card mesh): the replicated one op is
//!   the replicated composition bit for bit.
//! - **Its programs:** over a step's and a chunk's router shapes, the busiest unit's program
//!   cache, and all units' together, keep no more distinct programs, nor bytes, for the one op
//!   than for the composition (every shape runs the same set; a chunk's tile rows spread it).
//! - **Negative control:** the scale applied to the picks before the division
//!   (`tensor::probe_pick_normalize_scale_first`, a reordering a contract lever might make) is
//!   caught: the bits differ.

#![cfg(not(feature = "silicon"))]

use burn::tensor::{activation, Int, Tensor, TensorData};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{self, DramTensor, Elem, Eltwise};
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

fn op(kind: SfpuOp, scalar: f32) -> Eltwise {
    Eltwise {
        kind,
        scalar,
        scalar2: 0.0,
    }
}

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

/// A row of `cols` scores of one of eight patterns: sigmoid-like values in `(0, 1)` (0, 6, 7),
/// one NaN in three (1), infinities of both signs (2), all zeros (3), subnormals and signed
/// zeros (4), values whose sum overflows (5), negative values at odd columns (6).
fn row(pattern: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..cols)
        .map(|c| {
            let u = lcg(&mut s) as f32 / (1u64 << 31) as f32;
            match pattern % 8 {
                1 if c % 3 == 1 => f32::from_bits(0x7fc1_2345),
                2 if c % 5 == 0 => f32::INFINITY,
                2 if c % 5 == 1 => f32::NEG_INFINITY,
                3 => 0.0,
                4 => match c % 4 {
                    0 => f32::from_bits(0x0000_0042),
                    1 => -f32::from_bits(0x0070_0000),
                    2 => -0.0,
                    _ => 0.0,
                },
                5 => 3.0e38 * (0.5 + u / 2.0),
                6 if c % 2 == 1 => -u * 7.0,
                _ => u,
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

/// `[rows, k]` indices into `cols` columns: distinct in a row, but every third row repeats its
/// first index (a gather may name a column twice).
fn indices(rows: usize, cols: usize, k: usize, seed: u64) -> Vec<u32> {
    let mut s = seed | 1;
    (0..rows)
        .flat_map(|r| {
            let mut picked: Vec<u32> = Vec::with_capacity(k);
            while picked.len() < k {
                let c = (lcg(&mut s) % cols as u64) as u32;
                if !picked.contains(&c) || (r % 3 == 2 && picked.len() == 1) {
                    picked.push(c);
                }
            }
            picked
        })
        .collect()
}

/// Ops over NaN on the units the next op runs on: their slots and `Dst` rows hold NaN when it
/// starts.
fn prime(s: &mut Session<LibTtsim<'_>>) {
    let nan = s.upload(&vec![f32::NAN; 32 * 128], 32, 128).unwrap();
    let col = s.upload(&[f32::NAN; 32], 32, 1).unwrap();
    let a = s
        .eltwise(op(tt_kernels::kind::ADD, 0.0), &nan, Some(&nan))
        .unwrap();
    let b = s
        .eltwise(op(kind_sfpu::DIV, 0.0), &nan, Some(&col))
        .unwrap();
    for t in [nan, col, a, b] {
        s.free(t).unwrap();
    }
}

/// Today's composition: the pick, the sum, `+ eps`, the division by that column and `* scale`,
/// each the session's own op.
fn composed(
    s: &mut Session<LibTtsim<'_>>,
    x: &DramTensor,
    ids: &DramTensor,
    eps: Option<f32>,
    scale: Option<f32>,
) -> DramTensor {
    let picked = s.pick_columns(x, ids).unwrap();
    let mut sum = s.reduce(&picked, ReduceOp::Sum, Axis::Cols).unwrap();
    if let Some(e) = eps {
        let t = s
            .eltwise(op(tt_kernels::kind::ADD_SCALAR, e), &sum, None)
            .unwrap();
        s.free(std::mem::replace(&mut sum, t)).unwrap();
    }
    let mut p = s
        .eltwise(op(kind_sfpu::DIV, 0.0), &picked, Some(&sum))
        .unwrap();
    if let Some(c) = scale {
        let t = s
            .eltwise(op(tt_kernels::kind::MUL_SCALAR, c), &p, None)
            .unwrap();
        s.free(std::mem::replace(&mut p, t)).unwrap();
    }
    for t in [picked, sum] {
        s.free(t).unwrap();
    }
    p
}

type Case = (usize, usize, usize, Option<f32>, Option<f32>);

/// `(rows, cols, k, eps, scale)`.
fn cases() -> Vec<Case> {
    let both = (Some(1e-20f32), Some(2.5f32));
    vec![
        // Inkling's decode step: 128 experts, 8 picks.
        (1, 128, 8, both.0, both.1),
        (1, 128, 8, None, None),
        (1, 128, 8, Some(1e-20), None),
        (1, 128, 8, None, Some(0.7)),
        // Few and many picks, ragged columns.
        (3, 100, 2, Some(1e-6), Some(1.0)),
        (5, 256, 16, both.0, Some(0.37)),
        (2, 33, 4, both.0, both.1),
        // More source tiles than one pick reads (16, ragged: picks of 8 and 8 tiles).
        (3, 500, 8, both.0, both.1),
        // Several tile rows, the last ragged (a chunk's tokens).
        (40, 128, 8, both.0, both.1),
        (32, 64, 8, None, None),
    ]
}

/// A case's inputs, uploaded.
fn inputs(s: &mut Session<LibTtsim<'_>>, case: Case, n: usize) -> (DramTensor, DramTensor) {
    let (rows, cols, k, ..) = case;
    let x = s
        .upload(&matrix(rows, cols, n, 60 + n as u64), rows, cols)
        .unwrap();
    let ids = s
        .upload_bits(&indices(rows, cols, k, 70 + n as u64), rows, k, Elem::I32)
        .unwrap();
    (x, ids)
}

#[test]
fn the_one_op_is_the_composition() {
    with_session(|s| {
        for (n, case) in cases().into_iter().enumerate() {
            let (rows, cols, k, eps, scale) = case;
            let (x, ids) = inputs(s, case, n);
            assert!(s.pick_normalize_takes(&x, &ids), "{case:?}: taken");
            prime(s);
            let want = composed(s, &x, &ids, eps, scale);
            prime(s);
            let got = s.pick_normalize(&x, &ids, eps, scale).unwrap();
            assert_eq!(
                got.pad(),
                tensor::Pad::Undefined,
                "{case:?}: no padding claimed"
            );
            let (w, g) = (s.download(&want).unwrap(), s.download(&got).unwrap());
            assert_eq!(w.len(), rows * k);
            let differ = bits(&w)
                .iter()
                .zip(bits(&g))
                .filter(|(a, b)| **a != *b)
                .count();
            assert_eq!(
                bits(&g),
                bits(&w),
                "{case:?}: {differ} of {} datums differ from the composition",
                w.len()
            );
            let specials = w.iter().filter(|v| !v.is_finite() || **v == 0.0).count();
            println!(
                "MEASURE pick normalize: [{rows}, {cols}] k {k} eps {eps:?} scale {scale:?}: bit \
                 for bit the composition ({specials} of {} datums NaN, infinite or zero)",
                w.len()
            );
            for t in [x, ids, want, got] {
                s.free(t).unwrap();
            }
        }
    });
}

#[test]
fn negative_control_scale_first_is_caught() {
    with_session(|s| {
        let case: Case = (32, 128, 8, Some(1e-20), Some(2.5));
        let (x, ids) = inputs(s, case, 0);
        let want = composed(s, &x, &ids, case.3, case.4);
        tensor::probe_pick_normalize_scale_first(true);
        let got = s.pick_normalize(&x, &ids, case.3, case.4);
        tensor::probe_pick_normalize_scale_first(false);
        let got = got.unwrap();
        let (w, g) = (s.download(&want).unwrap(), s.download(&got).unwrap());
        let differ = bits(&w)
            .iter()
            .zip(bits(&g))
            .filter(|(a, b)| **a != *b)
            .count();
        println!(
            "MEASURE pick normalize: negative control: the scale first, {differ} of {} datums \
             differ",
            w.len()
        );
        assert!(differ > 0, "the scale applied first must change some bits");
        // And the op itself, the probe off again, is the composition.
        let again = s.pick_normalize(&x, &ids, case.3, case.4).unwrap();
        assert_eq!(bits(&s.download(&again).unwrap()), bits(&w));
        for t in [x, ids, want, got, again] {
            s.free(t).unwrap();
        }
    });
}

#[test]
fn refusals_name_the_shape() {
    with_session(|s| {
        let x = s.upload(&matrix(1, 128, 0, 1), 1, 128).unwrap();
        let one = s.upload_bits(&[3], 1, 1, Elem::I32).unwrap();
        let wide = s
            .upload_bits(&indices(1, 128, 17, 2), 1, 17, Elem::I32)
            .unwrap();
        let float_ids = s.upload(&[1.0, 2.0], 1, 2).unwrap();
        for ids in [&one, &wide, &float_ids] {
            assert!(!s.pick_normalize_takes(&x, ids));
            let e = s.pick_normalize(&x, ids, None, None).unwrap_err();
            assert!(e.to_string().contains("pick"), "{e}");
        }
        for t in [x, one, wide, float_ids] {
            s.free(t).unwrap();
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
                        Some((hash, (u64::from(words) * 4).next_multiple_of(16)))
                    }
                    _ => None,
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_one_op_keeps_no_more_programs_than_the_composition() {
    with_session(|s| {
        // A step's and a chunk's routers: `t` tokens of 128 experts, Inkling's scalars.
        let shapes: Vec<Case> = [1usize, 2, 8, 32, 40]
            .into_iter()
            .map(|t| (t, 128, 8, Some(1e-20), Some(2.5)))
            .collect();
        let data: Vec<(DramTensor, DramTensor)> = shapes
            .iter()
            .enumerate()
            .map(|(n, &c)| inputs(s, c, n))
            .collect();
        let composed_set = programs_placed(s, |s| {
            for (&c, (x, ids)) in shapes.iter().zip(&data) {
                let p = composed(s, x, ids, c.3, c.4);
                s.download(&p).unwrap();
                s.free(p).unwrap();
            }
        });
        let one_set = programs_placed(s, |s| {
            for (&c, (x, ids)) in shapes.iter().zip(&data) {
                let p = s.pick_normalize(x, ids, c.3, c.4).unwrap();
                s.download(&p).unwrap();
                s.free(p).unwrap();
            }
        });
        // The one op spreads a chunk's tile rows over units, each unit keeping the op's whole
        // set (the same set for every shape), where the composition's ops land elsewhere: so the
        // busiest unit and all units together, not unit by unit.
        let tally = |set: &[std::collections::BTreeMap<u64, u64>]| {
            let per: Vec<(usize, u64)> = set.iter().map(|m| (m.len(), m.values().sum())).collect();
            let most = per.iter().fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
            let all = per.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            (per, most, all)
        };
        let (c_per, c_most, c_all) = tally(&composed_set);
        let (o_per, o_most, o_all) = tally(&one_set);
        for (u, (c, o)) in c_per.iter().zip(&o_per).enumerate() {
            if c.1 + o.1 > 0 {
                println!(
                    "MEASURE pick normalize: unit {u}: the composition {} programs, {} bytes; the \
                     one op {} programs, {} bytes",
                    c.0, c.1, o.0, o.1
                );
            }
        }
        println!(
            "MEASURE pick normalize: the busiest unit {c_most:?} (programs, bytes) for the \
             composition, {o_most:?} for the one op; all units {c_all:?} and {o_all:?}"
        );
        assert!(
            o_most.0 <= c_most.0 && o_most.1 <= c_most.1,
            "the busiest unit: the one op {o_most:?}, the composition {c_most:?}"
        );
        assert!(
            o_all.0 <= c_all.0 && o_all.1 <= c_all.1,
            "all units: the one op {o_all:?}, the composition {c_all:?}"
        );
        for (x, ids) in data {
            s.free(x).unwrap();
            s.free(ids).unwrap();
        }
    });
}

// Through Burn: the fusion stream's patterns on `Tt`.

const H: usize = 256;
const EXPERTS: usize = 128;
const K: usize = 8;

fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
}

fn param<B: burn::tensor::backend::Backend, const D: usize>(
    seed: u64,
    shape: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(tt_tests::tp::fractions(seed, n), shape), d)
}

#[derive(Clone, Copy, Debug)]
enum Toy {
    /// Inkling's `route`: `sigmoid(x W)`, chosen by `+ bias`, weights the unbiased scores
    /// picked, `/ (sum + 1e-20) * scale`.
    Sigmoid,
    /// `tt_models::moe::softmax_routing`: `softmax(x W)` picked, `/ sum`.
    Softmax,
}

/// The toy router's weights (`[t, K]`) for `x` (`[t, H]`).
fn route<B: burn::tensor::backend::Backend>(
    toy: Toy,
    x: Tensor<B, 2>,
    d: &B::Device,
) -> Tensor<B, 2> {
    let logits = x.matmul(param::<B, 2>(120, [H, EXPERTS], d));
    match toy {
        Toy::Sigmoid => {
            let scores = activation::sigmoid(logits);
            let chosen = scores.clone() + param::<B, 2>(130, [1, EXPERTS], d);
            let ids: Tensor<B, 2, Int> = burn_tt::top_k_ids(&chosen, K).expect("a device top-k");
            let picked = scores.gather(1, ids);
            let sum = picked.clone().sum_dim(1).add_scalar(1e-20);
            (picked / sum).mul_scalar(2.5)
        }
        Toy::Softmax => {
            let probs = activation::softmax(logits, 1);
            let ids: Tensor<B, 2, Int> = burn_tt::top_k_ids(&probs, K).expect("a device top-k");
            let picked = probs.gather(1, ids);
            picked.clone() / picked.sum_dim(1)
        }
    }
}

fn eager_bits<B: burn::tensor::backend::Backend>(y: Tensor<B, 2>) -> Vec<u32> {
    bits(&y.into_data().to_vec::<f32>().unwrap())
}

/// The toy captured on `Tt` over `t` tokens: its weights' bits, and each entry's description.
fn traced(d: &burn_tt::TtDevice, toy: Toy, t: usize) -> (Vec<u32>, Vec<String>) {
    type B = burn_tt::Tt;
    let x = param::<B, 2>(150, [t, H], d);
    // Run eagerly first: the parameters resident before the capture, as a loaded model's.
    let _ = eager_bits(route(toy, x.clone(), d));
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        vec![burn_tt::resolve_float_tensor(
            &route(toy, x.clone(), d).into_primitive().tensor(),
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

/// Kernels and lists in the trace's entries (`what` lists each part's).
fn parts(entries: &[String]) -> usize {
    entries.iter().map(|w| w.matches(" + ").count() + 1).sum()
}

/// A file the forked children write and the test reads, named by the test's own process.
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step323_{name}_{parent}.bin"))
}

fn save(name: &str, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(saved(name), bytes).unwrap();
}

fn load(name: &str) -> Vec<u32> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    b.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn traced_routers_fuse_bit_for_bit() {
    let _ = saved("");
    for (toy, t) in [
        (Toy::Sigmoid, 1),
        (Toy::Sigmoid, 5),
        (Toy::Softmax, 1),
        (Toy::Softmax, 3),
    ] {
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_pick_normalize(false);
            let (got, entries) = traced(&d, toy, t);
            for w in &entries {
                println!("  off {w}");
            }
            let mut words = vec![entries.len() as u32, parts(&entries) as u32];
            words.extend(got);
            save("traced_off", &words);
        });
        let off = load("traced_off");
        let (old_entries, old_parts, off_bits) = (off[0] as usize, off[1] as usize, &off[2..]);
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_pick_normalize(true);
            burn_tt::reset_fusion_counters();
            let want = {
                type B = burn_tt::TtBackend;
                eager_bits(route(toy, param::<B, 2>(150, [t, H], &d), &d))
            };
            assert!(want.iter().any(|&w| w != 0), "{toy:?}: a result");
            let (got, entries) = traced(&d, toy, t);
            for w in &entries {
                println!("  on  {w}");
            }
            let fused = burn_tt::fused_count("tt_pick_normalize");
            println!(
                "MEASURE pick normalize: {toy:?} t {t}: {} entries traced ({old_entries} knob \
                 off), {} parts ({old_parts}); tt_pick_normalize ran {fused} times; bit for bit \
                 TtBackend and the knob off",
                entries.len(),
                parts(&entries)
            );
            assert_eq!(got, want, "{toy:?} t {t}: Tt traced against TtBackend");
            assert_eq!(off_bits, &want[..], "{toy:?} t {t}: Tt traced, knob off");
            assert!(fused > 0, "{toy:?} t {t}: the fusion stream's pattern ran");
            assert!(
                entries.len() <= old_entries,
                "{toy:?} t {t}: no more entries"
            );
            assert!(parts(&entries) < old_parts, "{toy:?} t {t}: fewer parts");
            burn_tt::set_pick_normalize(false);
        });
    }
}

// On two cards: `TpEngine::pick_normalize` (replicated, as the pick it begins with).

/// `bh_x2`'s two links, card 0 at `a` (`step291`).
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

type Tp<'a> = burn_tt::tp::TpEngine<LibTtsim<'a>>;

fn with_engine(f: impl FnOnce(&mut Tp<'_>)) {
    use tt_kernels::matmul::{Fidelity, SrcRoute};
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
    use burn_tt::engine::{BufferOps, EltwiseOps, ReduceOps, RowOps, TopKOps};
    with_engine(|e| {
        for (n, case) in [cases()[0], cases()[7]].into_iter().enumerate() {
            let (rows, cols, k, eps, scale) = case;
            let x = e
                .upload(&matrix(rows, cols, n, 80 + n as u64), rows, cols)
                .unwrap();
            let ids = e
                .upload_bits(&indices(rows, cols, k, 90 + n as u64), rows, k, Elem::I32)
                .unwrap();
            let picked = e.pick_columns(x, ids).unwrap().0;
            let sum = e
                .reduce(picked, ReduceOp::Sum, Axis::Cols, None, false)
                .unwrap()
                .0;
            let den = e
                .eltwise_op(
                    op(tt_kernels::kind::ADD_SCALAR, eps.unwrap()),
                    sum,
                    None,
                    None,
                )
                .unwrap()
                .0;
            let q = e
                .eltwise_op(op(kind_sfpu::DIV, 0.0), picked, Some(den), None)
                .unwrap()
                .0;
            let want = e
                .eltwise_op(
                    op(tt_kernels::kind::MUL_SCALAR, scale.unwrap()),
                    q,
                    None,
                    None,
                )
                .unwrap()
                .0;
            let got = e.pick_normalize(x, ids, eps, scale).unwrap().0;
            let (w, g) = (e.download(want).unwrap(), e.download(got).unwrap());
            assert_eq!(
                bits(&g),
                bits(&w),
                "{case:?}: two cards, the composition's bits"
            );
            println!("MEASURE pick normalize: two cards {case:?}: bit for bit the composition");
            for b in [x, ids, picked, sum, den, q, want, got] {
                e.free(b);
            }
        }
    });
}
