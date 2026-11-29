//! Data-parallel training, the op: `burn_tt::distributed::all_reduce` across cards.
//!
//! Two Burn devices at once, one a chip: on the simulator the `bh_x2` build (and `bh_x4` for
//! three ranks), every chip served by the simulator's one thread
//! (`burn_device::with_devices`); on silicon cards 0 and 1.
//!
//! What is claimed (`docs/plans/data-parallel-training.md`, "The contract"):
//!
//! * **Every card gets the host's fold, bit for bit.** On ordinary normals the cards' F32 add and
//!   multiply are IEEE's, so the oracle is the host folding the same parts left to right in rank
//!   order in F32 (Mean: times `fl(1/n)`), for ragged shapes and ranks 1-3.
//! * **Specials follow the card's own add**: signed zeros, subnormals, NaN, infinities and
//!   extremes reduce to what the same fold gives op by op on one card (the arithmetic of
//!   single-card gradient accumulation).
//! * **Rank order is the order given** (three ranks, given out of chip order), with operands that
//!   tell the orders apart: the reversed fold differs in bits, so a wrong order would fail here.
//!
//! Its transfers are charged to one hand-written op in burn-tt's report.
//!
//! Negative controls: Mean and Sum differ where they must; a transport that corrupts one bit of
//! one part in transit is caught by the same comparison; the order operands above.

use burn_tensor::{Tensor, TensorData, TensorMetadata, TensorPrimitive};
use burn_tt::distributed::{all_reduce, all_reduce_with, HostStaged, ReduceOp, Transport};
use burn_tt::{TtBackend, TtDevice, TtError, TtTensor};
use tt_tests::burn_device::{with_devices, Config};

/// `n` ordinary normals, both signs, magnitudes 1e-3 to ~30, from a fixed generator.
fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
            let mag = 1e-3 * 30_000f32.powf(u);
            if (s >> 20) & 1 == 1 {
                -mag
            } else {
                mag
            }
        })
        .collect()
}

/// `values` of `shape`, resident on `device`.
fn part(values: &[f32], shape: &[usize], device: &TtDevice) -> TtTensor {
    Tensor::<TtBackend, 3>::from_data(TensorData::new(values.to_vec(), padded(shape)), device)
        .to_device(device)
        .into_primitive()
        .tensor()
}

/// Every shape as rank 3, so one helper serves `[10]`, `[33, 70]` and `[3, 5, 7]`.
fn padded(shape: &[usize]) -> [usize; 3] {
    let mut s = [1; 3];
    s[3 - shape.len()..].copy_from_slice(shape);
    s
}

fn device_of(t: &TtTensor) -> TtDevice {
    Tensor::<TtBackend, 3>::from_primitive(TensorPrimitive::Float(t.clone())).device()
}

fn read(t: TtTensor) -> Vec<f32> {
    Tensor::<TtBackend, 3>::from_primitive(TensorPrimitive::Float(t))
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

/// The oracle: the host's IEEE fold, left to right in rank order.
fn host_fold(parts: &[Vec<f32>], op: ReduceOp) -> Vec<f32> {
    let scale = 1.0f32 / parts.len() as f32;
    (0..parts[0].len())
        .map(|i| {
            let s = parts[1..].iter().fold(parts[0][i], |acc, p| acc + p[i]);
            match op {
                ReduceOp::Sum => s,
                ReduceOp::Mean => s * scale,
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `got` equals `want` bit for bit, but any NaN equals any NaN (payloads are not part of the
/// contract).
fn same(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()))
}

const SHAPES: &[&[usize]] = &[&[10], &[33, 70], &[3, 5, 7], &[64, 128]];

#[test]
fn two_cards_get_the_host_fold_bit_for_bit() {
    with_devices(Config::default(), 2, |devices| {
        for (k, shape) in SHAPES.iter().enumerate() {
            let n: usize = shape.iter().product();
            let values: Vec<Vec<f32>> = (0..2).map(|r| normals(n, (10 * k + r) as u64)).collect();
            for op in [ReduceOp::Sum, ReduceOp::Mean] {
                let parts = devices
                    .iter()
                    .zip(&values)
                    .map(|(d, v)| part(v, shape, d))
                    .collect();
                let (out, report) = burn_tt::with_report(|| all_reduce(parts, op).unwrap());
                // One hand-written op in the report, nothing "(outside an op)": what a model
                // gate holding the run to native execution checks (`step294_dp_mnist`).
                for s in &report.0 {
                    assert!(s.hand_written, "{} is not hand-written:\n{report}", s.op);
                }
                assert!(
                    report.op(burn_tt::distributed::REPORT_OP).is_some(),
                    "{report}"
                );
                let want = host_fold(&values, op);
                for (d, t) in devices.iter().zip(out) {
                    assert_eq!(device_of(&t), *d);
                    assert!(t.computed_on_device(), "the fold ran on {d}");
                    let got = read(t);
                    assert_eq!(bits(&got), bits(&want), "{op:?} of {shape:?} on {d}");
                }
            }
            // Negative control: Mean is not Sum (the halving is visible in every element).
            assert_ne!(
                bits(&host_fold(&values, ReduceOp::Sum)),
                bits(&host_fold(&values, ReduceOp::Mean))
            );
        }
    });
}

/// burn-tt's `float_add` and `float_mul_scalar`, op by op on one card: the oracle for operands
/// outside the ordinary normals.
fn one_card_fold(parts: &[Vec<f32>], shape: &[usize], device: &TtDevice, op: ReduceOp) -> Vec<f32> {
    let t = |v: &Vec<f32>| {
        Tensor::<TtBackend, 3>::from_primitive(TensorPrimitive::Float(part(v, shape, device)))
    };
    let mut acc = t(&parts[0]);
    for p in &parts[1..] {
        acc = acc + t(p);
    }
    if op == ReduceOp::Mean {
        acc = acc.mul_scalar(1.0f32 / parts.len() as f32);
    }
    acc.into_data().to_vec::<f32>().unwrap()
}

#[test]
fn specials_reduce_as_the_cards_own_add_does() {
    let min_normal = f32::MIN_POSITIVE;
    let sub = f32::from_bits(1); // the smallest subnormal
    let a = vec![
        0.0,
        -0.0,
        -0.0,
        sub,
        -sub,
        min_normal,
        f32::INFINITY,
        f32::INFINITY,
        f32::NAN,
        f32::MAX,
        -f32::MAX,
        1.0,
        min_normal / 2.0, // subnormal
        3.0,
        -min_normal,
        1e30,
    ];
    let b = vec![
        -0.0,
        0.0,
        -0.0,
        sub,
        sub,
        -min_normal / 2.0,
        f32::NEG_INFINITY,
        1.0,
        1.0,
        f32::MAX,
        -f32::MAX,
        -1.0,
        min_normal / 2.0,
        f32::NAN,
        min_normal / 4.0,
        -1e30,
    ];
    let shape = [a.len()];
    with_devices(Config::default(), 2, |devices| {
        for op in [ReduceOp::Sum, ReduceOp::Mean] {
            let parts = vec![part(&a, &shape, &devices[0]), part(&b, &shape, &devices[1])];
            let out: Vec<Vec<f32>> = all_reduce(parts, op)
                .unwrap()
                .into_iter()
                .map(read)
                .collect();
            let want = one_card_fold(&[a.clone(), b.clone()], &shape, &devices[0], op);
            for (r, got) in out.iter().enumerate() {
                assert!(
                    same(got, &want),
                    "{op:?} on rank {r}: {:08x?}\nthe one-card fold: {:08x?}",
                    bits(got),
                    bits(&want)
                );
            }
            // Where the operands are ordinary normals with a normal IEEE sum, the host agrees.
            let host = host_fold(&[a.clone(), b.clone()], op);
            for i in [11, 15] {
                assert_eq!(out[0][i].to_bits(), host[i].to_bits(), "element {i}");
            }
            println!(
                "{op:?}: card {:08x?}\n      host {:08x?}",
                bits(&out[0]),
                bits(&host)
            );
        }
    });
}

/// Three ranks on the four-chip build, given out of chip order. `1 + 2^-24 + 2^-24` left to
/// right rounds both small terms away (ties to even); right to left their sum survives.
#[cfg(not(feature = "silicon"))]
#[test]
fn three_ranks_fold_in_the_order_given() {
    let tiny = 2f32.powi(-24);
    let r0: Vec<f32> = vec![1.0, 3.0, -2.5, 1e-3, 8.0];
    let r1: Vec<f32> = vec![tiny, 0.5, 1.25, 2e-3, -8.0];
    let r2: Vec<f32> = vec![tiny, 0.25, 0.125, 4e-3, 1e-7];
    let values = vec![r0, r1, r2];
    let reversed = host_fold(
        &[values[2].clone(), values[1].clone(), values[0].clone()],
        ReduceOp::Sum,
    );
    assert_ne!(
        bits(&host_fold(&values, ReduceOp::Sum))[0],
        bits(&reversed)[0],
        "the operands must tell the orders apart"
    );
    let shape = [values[0].len()];
    with_devices(Config::default(), 3, |devices| {
        // Ranks: chip 2, chip 0, chip 1.
        let order = [devices[2], devices[0], devices[1]];
        for op in [ReduceOp::Sum, ReduceOp::Mean] {
            let parts = order
                .iter()
                .zip(&values)
                .map(|(d, v)| part(v, &shape, d))
                .collect();
            let out = all_reduce(parts, op).unwrap();
            let want = host_fold(&values, op);
            for (d, t) in order.iter().zip(out) {
                assert_eq!(device_of(&t), *d);
                let got = read(t);
                assert_eq!(bits(&got), bits(&want), "{op:?} on {d}");
                if op == ReduceOp::Sum {
                    assert_ne!(bits(&got)[0], bits(&reversed)[0], "reversed order on {d}");
                }
            }
        }
    });
}

/// A transport that flips the top mantissa bit of rank 1's first element on its way to rank 0:
/// a change no rounding of the sum can hide.
struct Corrupting;

impl Transport for Corrupting {
    fn name(&self) -> &'static str {
        "corrupting"
    }
    fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError> {
        let mut out = HostStaged.all_gather(parts)?;
        let victim = out[0][1].clone();
        let shape = victim.shape().to_vec();
        let mut v = read(victim);
        v[0] = f32::from_bits(v[0].to_bits() ^ (1 << 22));
        out[0][1] = part(&v, &shape, &device_of(&parts[0]));
        Ok(out)
    }
}

#[test]
fn a_transport_that_corrupts_a_part_is_caught() {
    with_devices(Config::default(), 2, |devices| {
        let shape = [33, 70];
        let n = 33 * 70;
        let values: Vec<Vec<f32>> = (0..2).map(|r| normals(n, 90 + r as u64)).collect();
        let parts = devices
            .iter()
            .zip(&values)
            .map(|(d, v)| part(v, &shape, d))
            .collect();
        let out = all_reduce_with(&Corrupting, parts, ReduceOp::Sum).unwrap();
        let want = host_fold(&values, ReduceOp::Sum);
        let got: Vec<Vec<f32>> = out.into_iter().map(read).collect();
        assert_ne!(
            bits(&got[0]),
            bits(&want),
            "rank 0's fold saw the corrupted part"
        );
        assert_eq!(bits(&got[1]), bits(&want), "rank 1's did not");
    });
}
