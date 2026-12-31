//! A small multi-row statistic and its apply as one op (`docs/learnings/performance-log.md`;
//! `tt_kernels::tensor::row_statistic_apply`): a decode step's heads -- up to 32 rows of up to
//! 256 columns, Inkling's v head norm (`[8, 128]`), its q/k L2 clips (`[24, 128]`, `[8, 128]`,
//! `[24, 16]`), Qwen3.5-4B's `q_norm` / `k_norm` (`[16, 256]`, `[4, 256]`) and its Gated
//! DeltaNet's head norms (`[16, 128]`, `[32, 128]`) -- where the statistic ran as an op on one unit
//! and the division (or product), the scale's product and a BF16 narrowing ran after its barrier.
//! Each job reads its tile row once, computes every row's statistic, applies it to its run of the
//! same tiles, multiplies by `gamma` and writes its run.
//!
//! The claims:
//! - **Bit for bit today's composition** (ADR 0005), for 1, 8, 24 and 32 rows of 64, 128 and 256
//!   columns, and a ragged 16 and 100: the RMS norm with and without `gamma`, F32 and BF16 results
//!   (BF16 packed as FP32 on the simulator, `Out::Bf16AsFp32`), and the L2 clip at Inkling's
//!   thresholds. The composition is the session's ops run apart (`Session::rms`, `kind_sfpu::DIV`
//!   by its column, `kind::MUL` by `gamma`; `Session::l2_clip_factor`, `kind::MUL` by its
//!   column), and `session::set_row_stat_apply(false)` runs exactly those.
//!   Rows hold signed zeros, subnormals, NaN, both infinities, a sum of squares that overflows,
//!   squares that underflow, and an all-zero row; `gamma` holds the same classes. Every run is
//!   preceded by ops over NaN on the same units, so a row the programs skip reads NaN.
//! - **One op:** fewer ownership regions than the composition (one against two or three).
//! - **Padding:** a ragged producer (`ADD` of two `[17, 70]` tensors, its padding whatever `Dst`
//!   held) normed, then summed over its rows and over its columns: the result claims
//!   `Pad::Undefined` and both reductions are the composition's, bit for bit.
//! - **Negative controls:** the statistic programmed for the first row group alone
//!   (`RowStatProbe::FirstRows`: rows past 3 divided by what `Dst` held) and `gamma` left out
//!   (`RowStatProbe::SkipGamma`) each differ from the composition.
//! - **On `burn_tt::Tt`, traced:** a toy Inkling attention block's norms (the q/k/rel L2 clips
//!   through `Tt`'s chain fuser, the v head norm through `burn_tt::rms_norm`) and a toy Qwen3.5 head
//!   norm (q/k on a slice of the fused projection, the DeltaNet's q/k and gated norms), captured
//!   and replayed over new inputs, bit for bit the old path's capture and replays, with fewer
//!   trace entries (printed before and after).

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, OutputPayload, Tt, TtDevice, TtTensor};
use tt_kernels::kind;
use tt_kernels::session::{self as session, RowStatProbe, Session, TileChoice};
use tt_kernels::sfpu::kernel::Out;
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{self, DramTensor, Elem, Eltwise, Pad};
use tt_tests::burn_device::{with_device, Config};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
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

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

const EPS: f32 = 1e-6;
/// Inkling's `qk_clip` and `rel_clip`, and a bound no row reaches.
const CLIPS: [f32; 3] = [22.627417, 8.0, 0.03];

/// A row of `cols` values of one of eight patterns: ordinary values (0, 6, 7 at three scales),
/// an all-zero row of both signs (1), a NaN among ordinary values (2), both infinities (3),
/// subnormals and signed zeros (4), and values whose squares overflow (5).
fn row(pattern: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..cols)
        .map(|c| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            match pattern % 8 {
                1 => {
                    if c % 2 == 0 {
                        0.0
                    } else {
                        -0.0
                    }
                }
                2 if c == cols / 3 => f32::from_bits(0x7fc1_2345),
                3 if c == 1 => f32::INFINITY,
                3 if c == cols - 1 => f32::NEG_INFINITY,
                4 => match c % 4 {
                    0 => f32::from_bits(0x0000_0042),
                    1 => -f32::from_bits(0x0070_0000),
                    2 => -0.0,
                    _ => u * 1e-3,
                },
                5 => u.signum() * 3.0e38,
                6 => u * 1.0e-30,
                7 => u * 4.0e3,
                _ => u * 2.0,
            }
        })
        .collect()
}

/// `[rows, cols]` of [`row`]s, row `r` of pattern `first + r`.
fn matrix(rows: usize, cols: usize, first: usize, seed: u64) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| row(first + r, cols, seed + r as u64))
        .collect()
}

/// A scale of every class: ordinary values near one, signed zeros, a subnormal, both
/// infinities and a NaN.
fn gamma_values(cols: usize, seed: u64) -> Vec<f32> {
    let mut g = row(0, cols, seed);
    for (i, v) in g.iter_mut().enumerate() {
        *v = match i % 23 {
            3 => -0.0,
            5 => 0.0,
            7 => f32::from_bits(0x0000_0101),
            11 => f32::INFINITY,
            13 => f32::NAN,
            17 => f32::NEG_INFINITY,
            _ => 1.0 + *v * 0.25,
        };
    }
    g
}

fn op(kind: SfpuOp) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// Ops over `[32, cols]` of NaN on the units the next op runs on: their slots and `Dst` rows
/// hold NaN when it starts.
fn prime<T: tt_device::Transport>(s: &mut Session<T>, cols: usize) {
    let nan = s.upload(&vec![f32::NAN; 32 * cols], 32, cols).unwrap();
    let col = s.upload(&[f32::NAN; 32], 32, 1).unwrap();
    let a = s.eltwise(op(kind::ADD), &nan, Some(&nan)).unwrap();
    let b = s.eltwise(op(kind_sfpu::DIV), &nan, Some(&col)).unwrap();
    for t in [nan, col, a, b] {
        s.free(t).unwrap();
    }
}

/// What a norm or clip is asked for.
#[derive(Clone, Copy, Debug)]
enum Case {
    Rms { gamma: bool, out: Elem },
    Clip(f32),
}

/// Today's composition: the statistic, the element-wise op by its column, the product by
/// `gamma`, the last op making `out` (`Session::rms_norm_as` and `Session::l2_clip` off the
/// fused path, run as the session's own ops).
fn composed<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    gamma: Option<&DramTensor>,
    case: Case,
) -> DramTensor {
    match case {
        Case::Rms { out, .. } => {
            let stat = s.rms(x, EPS).unwrap();
            let last = if gamma.is_some() { None } else { Some(out) };
            let q = s
                .eltwise3_as(op(kind_sfpu::DIV), x, Some(&stat), None, last)
                .unwrap();
            s.free(stat).unwrap();
            let Some(g) = gamma else {
                return q;
            };
            let p = s
                .eltwise3_as(op(kind::MUL), &q, Some(g), None, Some(out))
                .unwrap();
            s.free(q).unwrap();
            p
        }
        Case::Clip(t) => {
            let factor = s.l2_clip_factor(x, 1e-6, t, 1.0).unwrap();
            let y = s.eltwise(op(kind::MUL), x, Some(&factor)).unwrap();
            s.free(factor).unwrap();
            y
        }
    }
}

/// The session's own call (`rms_norm_as`, `l2_clip`) with the one op on or off: the result and
/// the regions it took.
fn called<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    gamma: Option<&DramTensor>,
    case: Case,
    one_op: bool,
) -> (DramTensor, u64) {
    session::set_row_stat_apply(one_op);
    let before = s.dataflow_stats().regions;
    let y = match case {
        Case::Rms { out, .. } => s.rms_norm_as(x, gamma, EPS, out).unwrap(),
        Case::Clip(t) => s.l2_clip(x, 1e-6, t, 1.0).unwrap(),
    };
    let regions = s.dataflow_stats().regions - before;
    session::set_row_stat_apply(true);
    (y, regions)
}

/// A BF16 result packed as FP32 on the simulator (it refuses the BF16 pack), as BF16 on silicon.
fn bf16_out() -> Out {
    if cfg!(feature = "silicon") {
        Out::Bf16
    } else {
        Out::Bf16AsFp32
    }
}

/// A result's datums as 32-bit patterns: FP32 slots as they are; a BF16 result packed in BF16
/// slots (silicon's `Out::Bf16`, which `download_bits` refuses) by its own transfer, each
/// pattern widened exactly (`<< 16`), so the comparison stays bit for bit.
fn bits<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<u32> {
    match s.download_bits(t) {
        Ok(v) => v,
        Err(_) => {
            let packed = t.as_bf16().expect("a result in BF16 slots");
            let v = s.download_bf16(&packed).unwrap();
            v.into_iter().map(|h| u32::from(h) << 16).collect()
        }
    }
}

fn first_differing(got: &[u32], want: &[u32], cols: usize) -> Option<String> {
    let i = got.iter().zip(want).position(|(a, b)| a != b)?;
    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
    Some(format!(
        "{n} of {} differ; first ({}, {}): {:#010x} for {:#010x}",
        got.len(),
        i / cols,
        i % cols,
        got[i],
        want[i]
    ))
}

/// `case` on `[rows, cols]`: the one op against the composition and against the knob off.
fn check<T: tt_device::Transport>(
    s: &mut Session<T>,
    rows: usize,
    cols: usize,
    first: usize,
    case: Case,
) {
    let what = format!("{case:?} [{rows}, {cols}], rows from pattern {first}");
    let seed = (rows * 1000 + cols + first) as u64;
    let x = s
        .upload(&matrix(rows, cols, first, seed), rows, cols)
        .unwrap();
    let gamma = match case {
        Case::Rms { gamma: true, .. } => {
            Some(s.upload(&gamma_values(cols, seed), 1, cols).unwrap())
        }
        _ => None,
    };
    let bf16 = matches!(
        case,
        Case::Rms {
            out: Elem::BF16,
            ..
        }
    );
    if bf16 {
        tensor::probe_bf16_result(bf16_out());
    }
    prime(s, cols);
    let want = composed(s, &x, gamma.as_ref(), case);
    prime(s, cols);
    let (one, one_regions) = called(s, &x, gamma.as_ref(), case, true);
    prime(s, cols);
    let (off, off_regions) = called(s, &x, gamma.as_ref(), case, false);
    if bf16 {
        tensor::probe_bf16_result(Out::Bf16);
    }
    let [w, o, f] = [&want, &one, &off].map(|t| bits(s, t));
    if let Some(d) = first_differing(&o, &w, cols) {
        panic!("{what}: the one op against the composition: {d}");
    }
    if let Some(d) = first_differing(&f, &w, cols) {
        panic!("{what}: the old path against the composition: {d}");
    }
    // A tensor of whole tiles has no padding to claim.
    if rows % 32 != 0 || cols % 32 != 0 {
        assert_eq!(one.pad(), Pad::Undefined, "{what}: the claim");
    }
    assert!(
        one_regions < off_regions,
        "{what}: {one_regions} regions as one op, {off_regions} apart"
    );
    for t in [Some(x), gamma, Some(want), Some(one), Some(off)]
        .into_iter()
        .flatten()
    {
        s.free(t).unwrap();
    }
}

const ROWS: [usize; 4] = [1, 8, 24, 32];
const COLS: [usize; 5] = [64, 128, 256, 16, 100];

#[test]
fn the_rms_norm_is_the_composition_bit_for_bit() {
    with_session(|s| {
        for cols in COLS {
            for rows in ROWS {
                // One row: each pattern in turn.
                let firsts: &[usize] = if rows == 1 {
                    &[0, 1, 2, 3, 4, 5, 6, 7]
                } else {
                    &[0, 3]
                };
                for &first in firsts {
                    for (gamma, out) in [(true, Elem::F32), (false, Elem::F32), (true, Elem::BF16)]
                    {
                        check(s, rows, cols, first, Case::Rms { gamma, out });
                    }
                }
            }
        }
        // Without `gamma`, the division makes the BF16 result.
        check(
            s,
            24,
            128,
            0,
            Case::Rms {
                gamma: false,
                out: Elem::BF16,
            },
        );
    });
}

#[test]
fn the_l2_clip_is_the_composition_bit_for_bit() {
    with_session(|s| {
        for cols in COLS {
            for rows in ROWS {
                let firsts: &[usize] = if rows == 1 {
                    &[0, 1, 2, 3, 4, 5, 6, 7]
                } else {
                    &[0, 5]
                };
                for &first in firsts {
                    for t in CLIPS {
                        check(s, rows, cols, first, Case::Clip(t));
                    }
                }
            }
        }
    });
}

/// A ragged producer's result (its padding whatever `Dst` held) normed with its scale, then
/// summed over rows and over columns: the norm claims undefined padding, and both reductions are
/// the composition's, bit for bit.
#[test]
fn a_ragged_norm_feeds_its_reductions_as_the_composition() {
    with_session(|s| {
        let (rows, cols) = (17usize, 70usize);
        let a = s.upload(&matrix(rows, cols, 0, 3), rows, cols).unwrap();
        let b = s.upload(&matrix(rows, cols, 7, 4), rows, cols).unwrap();
        let g = s.upload(&gamma_values(cols, 5), 1, cols).unwrap();
        let mut results = Vec::new();
        for one_op in [true, false] {
            prime(s, cols);
            let x = s.eltwise(op(kind::ADD), &a, Some(&b)).unwrap();
            assert_eq!(x.pad(), Pad::Undefined, "the producer's claim");
            prime(s, cols);
            let case = Case::Rms {
                gamma: true,
                out: Elem::F32,
            };
            let (y, _) = called(s, &x, Some(&g), case, one_op);
            assert_eq!(y.pad(), Pad::Undefined, "one op {one_op}: the norm's claim");
            let over_rows = s.sum_rows(&y).unwrap();
            let over_cols = s.reduce(&y, ReduceOp::Sum, Axis::Cols).unwrap();
            let max_cols = s.reduce(&y, ReduceOp::Max, Axis::Cols).unwrap();
            results
                .push([&y, &over_rows, &over_cols, &max_cols].map(|t| s.download_bits(t).unwrap()));
            for t in [x, y, over_rows, over_cols, max_cols] {
                s.free(t).unwrap();
            }
        }
        for (i, what) in [
            "norm",
            "sum over rows",
            "sum over columns",
            "max over columns",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(results[0][i], results[1][i], "{what}");
        }
        for t in [a, b, g] {
            s.free(t).unwrap();
        }
    });
}

/// The gate sees each row's statistic and the scale: the statistic programmed for the first row
/// group alone, and `gamma` left out, each give other bits than the composition.
#[test]
fn a_wrong_statistic_or_a_missing_scale_differs() {
    with_session(|s| {
        for (rows, cols) in [(8usize, 128usize), (24, 64), (32, 256)] {
            for probe in [RowStatProbe::FirstRows, RowStatProbe::SkipGamma] {
                let x = s.upload(&matrix(rows, cols, 0, 9), rows, cols).unwrap();
                let g = s.upload(&gamma_values(cols, 10), 1, cols).unwrap();
                let case = Case::Rms {
                    gamma: true,
                    out: Elem::F32,
                };
                prime(s, cols);
                let want = composed(s, &x, Some(&g), case);
                prime(s, cols);
                session::probe_row_stat_apply(probe);
                let (got, _) = called(s, &x, Some(&g), case, true);
                session::probe_row_stat_apply(RowStatProbe::Off);
                let [w, o] = [&want, &got].map(|t| s.download_bits(t).unwrap());
                let differ = first_differing(&o, &w, cols);
                println!("{probe:?} [{rows}, {cols}]: {differ:?}");
                assert!(differ.is_some(), "{probe:?} [{rows}, {cols}]: no bit moved");
                if probe == RowStatProbe::FirstRows {
                    // Rows 0 to 3 are still their own.
                    assert_eq!(o[..4 * cols], w[..4 * cols], "{probe:?}: the first rows");
                }
                for t in [x, g, want, got] {
                    s.free(t).unwrap();
                }
            }
        }
        // The L2 clip's control: the factor of the first row group alone.
        let (rows, cols) = (24, 128);
        let x = s.upload(&matrix(rows, cols, 0, 11), rows, cols).unwrap();
        prime(s, cols);
        let want = composed(s, &x, None, Case::Clip(8.0));
        prime(s, cols);
        session::probe_row_stat_apply(RowStatProbe::FirstRows);
        let (got, _) = called(s, &x, None, Case::Clip(8.0), true);
        session::probe_row_stat_apply(RowStatProbe::Off);
        let [w, o] = [&want, &got].map(|t| s.download_bits(t).unwrap());
        assert!(
            first_differing(&o, &w, cols).is_some(),
            "the clip's first rows alone: no bit moved"
        );
        for t in [x, want, got] {
            s.free(t).unwrap();
        }
    });
}

// ---- On `burn_tt::Tt`, traced ----

fn native<const D: usize>(t: Tensor<Tt, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => burn_tt::resolve_float_tensor(&t),
        TensorPrimitive::QFloat(_) => unreachable!(),
    }
}

/// A resident input of ordinary values, a row of zeros, and in its last row a NaN and an
/// infinity.
fn input<const D: usize>(shape: [usize; D], seed: u64, d: &TtDevice) -> Tensor<Tt, D> {
    let cols = shape[D - 1];
    let n: usize = shape.iter().product();
    let mut v = matrix(n / cols, cols, 0, seed);
    for (i, x) in v.iter_mut().enumerate() {
        // Ordinary rows (patterns 0, 6, 7 are scaled values; keep them near one).
        if !x.is_finite() || x.abs() > 1e4 || (x.abs() < 1e-20 && *x != 0.0) {
            *x = (i % 13) as f32 * 0.37 - 2.0;
        }
    }
    let rows = n / cols;
    if rows > 2 {
        v[cols..2 * cols].iter_mut().for_each(|x| *x = 0.0);
        v[(rows - 1) * cols] = f32::NAN;
        v[(rows - 1) * cols + 1] = f32::INFINITY;
    }
    let t = Tensor::<Tt, D>::from_data(TensorData::new(v, shape), d);
    native(t.clone()).ensure_resident();
    t
}

fn payload_bits(out: &[OutputPayload]) -> Vec<Vec<u32>> {
    out.iter()
        .map(|o| match o {
            OutputPayload::F32(v) => v.iter().map(|x| x.to_bits()).collect(),
            other @ OutputPayload::Bits(_) => panic!("an output as {other:?}"),
        })
        .collect()
}

/// `step` captured over `inputs` (made by `make`) and replayed twice over new values: every
/// output's bits at the capture and the replays, and the trace's entries.
fn traced<const D: usize>(
    d: &TtDevice,
    make: impl Fn(u64) -> Vec<Tensor<Tt, D>>,
    step: impl Fn(&[Tensor<Tt, D>]) -> Vec<Tensor<Tt, D>>,
    one_op: bool,
) -> (Vec<Vec<Vec<u32>>>, usize) {
    session::set_row_stat_apply(one_op);
    let xs = make(1);
    let natives: Vec<TtTensor> = xs.iter().map(|x| native(x.clone())).collect();
    let refs: Vec<&TtTensor> = natives.iter().collect();
    let (trace, first) =
        burn_tt::TracedInference::capture(&refs, || step(&xs).into_iter().map(native).collect())
            .unwrap();
    let mut out = vec![payload_bits(&first)];
    for seed in [2u64, 3] {
        let values = make(seed)
            .into_iter()
            .map(|x| InputPayload::F32(x.into_data().to_vec::<f32>().unwrap()))
            .collect();
        out.push(payload_bits(&trace.run(values).unwrap()));
    }
    let ops = trace.ops().unwrap();
    let entries = ops.len();
    let names: Vec<_> = ops.iter().map(|o| (o.label, o.what, o.barrier)).collect();
    println!("one op {one_op}: {names:?}");
    session::set_row_stat_apply(true);
    let _ = d;
    (out, entries)
}

fn tt_config() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::Count(8)),
        ..Config::default()
    }
}

/// Inkling's `l2_clip`, as written there (`Tt`'s chain fuser takes it).
fn l2_clip<const D: usize>(x: Tensor<Tt, D>, t: f64) -> Tensor<Tt, D> {
    let norm = (x.clone() * x.clone()).sum_dim(D - 1).sqrt();
    x * norm.add_scalar(1e-6).recip().mul_scalar(t).clamp_max(1.0)
}

/// Inkling's `unit`: an RMS norm with a scale of ones (`burn_tt::rms_norm`).
fn unit<const D: usize>(x: Tensor<Tt, D>, ones: &Tensor<Tt, 1>) -> Tensor<Tt, D> {
    burn_tt::rms_norm(&x, ones, 1e-6).expect("burn_tt::rms_norm runs on Tt")
}

/// A decode step of Inkling 2 Mini's attention, its norms: q (`[1, 1, 24, 128]`) times its
/// learned scale and clipped, k (`[1, 1, 8, 128]`) clipped, v (`[1, 1, 8, 128]`) normed, the
/// position bias's `rs` (`[1, 1, 24, 16]`) clipped. (The cache's BF16 cast of v stays an op of its
/// own either way; the simulator refuses its BF16 pack.)
#[test]
fn a_toy_inkling_attention_block_s_norms_trace_bit_for_bit_in_fewer_entries() {
    with_device(tt_config(), |d| {
        let ones = Tensor::<Tt, 1>::ones([128], &d);
        native(ones.clone()).ensure_resident();
        let scale = input([1, 1, 24 * 128], 99, &d);
        let make = |seed: u64| {
            vec![
                input([1, 1, 24, 128], 10 * seed, &d),
                input([1, 1, 8, 128], 10 * seed + 1, &d),
                input([1, 1, 8, 128], 10 * seed + 2, &d),
                input([1, 1, 24, 16], 10 * seed + 3, &d),
            ]
        };
        let step = |x: &[Tensor<Tt, 4>]| {
            let q =
                (x[0].clone().reshape([1, 1, 24 * 128]) * scale.clone()).reshape([1, 1, 24, 128]);
            let q = l2_clip(q, 22.627416997969522);
            let k = l2_clip(x[1].clone(), 22.627416997969522);
            let v = unit(x[2].clone(), &ones);
            let rs = l2_clip(x[3].clone(), 8.0);
            vec![q, k, v, rs]
        };
        let (old, before) = traced(&d, make, step, false);
        let (new, after) = traced(&d, make, step, true);
        println!("Inkling's attention norms: {before} entries before, {after} after");
        for (run, (o, n)) in old.iter().zip(&new).enumerate() {
            for (i, (o, n)) in o.iter().zip(n).enumerate() {
                assert!(o == n, "run {run}, output {i}: other bits");
            }
        }
        assert!(after < before, "{after} entries against {before}");
    });
}

/// Qwen3.5-4B's per-head norms at a decode step: `q_norm` on the query half of each head of the
/// fused `q|gate` projection (`[1, 1, 16, 512]`, a slice of 256), `k_norm` (`[1, 1, 4, 256]`),
/// each `x / rms (1 + w)`; the Gated DeltaNet's q/k unit norms (`[1, 1, 16, 128]`, a scale row)
/// and its gated output norm (`[1, 1, 32, 128]`, times `silu(z)`).
#[test]
fn a_toy_qwen35_head_norm_traces_bit_for_bit_in_fewer_entries() {
    with_device(tt_config(), |d| {
        let w = |n: usize, seed: u64| {
            let t = input([1, 1, n], seed, &d)
                .reshape([n])
                .mul_scalar(0.1)
                .add_scalar(1.0);
            native(t.clone()).ensure_resident();
            t
        };
        let (wq, wk, wd, wg) = (w(256, 50), w(256, 51), w(128, 52), w(128, 53));
        let make = |seed: u64| {
            vec![
                input([1, 1, 16, 512], 10 * seed, &d),
                input([1, 1, 4, 256], 10 * seed + 1, &d),
                input([1, 1, 16, 128], 10 * seed + 2, &d),
                input([1, 1, 32, 128], 10 * seed + 3, &d),
                input([1, 1, 32, 128], 10 * seed + 4, &d),
            ]
        };
        let step = |x: &[Tensor<Tt, 4>]| {
            let q = x[0].clone().slice([0..1, 0..1, 0..16, 0..256]);
            let q = burn_tt::rms_norm(&q, &wq, 1e-6).unwrap();
            let k = burn_tt::rms_norm(&x[1], &wk, 1e-6).unwrap();
            let u = burn_tt::rms_norm(&x[2], &wd, 1e-6 / 128.0).unwrap();
            let z = burn::tensor::activation::silu(x[4].clone());
            let o = z * burn_tt::rms_norm(&x[3], &wg, 1e-6).unwrap();
            vec![q, k, u, o]
        };
        let (old, before) = traced(&d, make, step, false);
        let (new, after) = traced(&d, make, step, true);
        println!("Qwen3.5's head norms: {before} entries before, {after} after");
        for (run, (o, n)) in old.iter().zip(&new).enumerate() {
            for (i, (o, n)) in o.iter().zip(n).enumerate() {
                assert!(o == n, "run {run}, output {i}: other bits");
            }
        }
        assert!(after < before, "{after} entries against {before}");
    });
}
