//! A few rows too long for one reduction run, split over units (`Session::reduce_in`,
//! `tensor::reduce_split_partials`): each 16 tiles of a row accumulated by a job of its own, then
//! the accumulators reduced. Before, one unit a tile row carried its partial from chunk to chunk
//! through GDDR, so a decode step's softmax over a long cache folded its row twice on one unit.
//!
//! The claims:
//! - **A maximum keeps its bits** (`reference`, the chained programs'), NaNs, infinities, signed
//!   zeros and subnormals riding along, with and without a softmax's clamp, and is split without
//!   being asked.
//! - **A sum is split only where asked** (the performance contract, ADR 0008): its bits are then
//!   `reference_split`'s, the same on one unit and on four, and within `split_depth` roundings of
//!   the exact sum; unasked they are `reference`'s.
//! - **Through Burn:** a long sum captured on `Tt`, whose ops run on another thread than the one
//!   `with_numerics` is set on, is its contract's model bit for bit. Attention over one query row
//!   and 7,400 keys splits two reductions under the performance contract and only the maximum
//!   under the reference one, each within the derived bound of burn-flex. A long integer sum is
//!   exact.
//!
//! **Negative controls:** `reference_split` and `reference` differ on the sum's data, so equality
//! with one is not equality with the other; and the row's largest value is put in each chunk in
//! turn, so a chunk left out of the second half is seen.

use burn::tensor::{module, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{with_numerics, Numerics, Tt, TtBackend};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::{kind_sfpu, EXP_BOUND};
use tt_kernels::sfpu::reduce::{
    reference, reference_split, split_depth, Axis, ReduceOp, ROW_CHUNK,
};
use tt_kernels::tensor::reduce_splits;
use tt_tests::burn_device::{with_device, Config};
use tt_ttsim::fork_scope;

/// Columns of a row too long for one run, its last tile ragged.
const LONG: usize = 32 * 230 + 5;

#[cfg(not(feature = "silicon"))]
fn with_units(count: usize, test: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    fork_scope(|| {
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        let mut session = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
            |_, _| Ok(None),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(feature = "silicon")]
fn with_units(count: usize, test: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    fork_scope(|| {
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Values in [0, 1), as a softmax's exponentials.
fn fractions(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn split_reductions_are_their_models_on_any_number_of_units() {
    for units in [1, 4] {
        with_units(units, |s| {
            for (rows, cols) in [(1, LONG), (16, 32 * 272), (40, LONG)] {
                assert!(reduce_splits(ReduceOp::Max, [rows, cols], None));
                let plain = fractions((rows * cols) as u64, rows * cols);
                let mut special = plain.clone();
                for (i, v) in special.iter_mut().enumerate() {
                    match i % 4099 {
                        7 if i / cols % 5 == 0 => *v = f32::NAN,
                        11 if i / cols % 5 == 1 => *v = f32::INFINITY,
                        13 => *v = f32::NEG_INFINITY,
                        17 => *v = f32::from_bits(1),
                        19 => *v = -0.0,
                        _ => {}
                    }
                }
                let a = s.upload(&special, rows, cols).unwrap();
                let y = s.reduce(&a, ReduceOp::Max, Axis::Cols).unwrap();
                let want = reference(ReduceOp::Max, Axis::Cols, &special, rows, cols);
                assert_eq!(
                    bits(&s.download(&y).unwrap()),
                    bits(&want),
                    "{units} units, the maximum of [{rows}, {cols}]"
                );
                s.free(y).unwrap();
                s.free(a).unwrap();

                let a = s.upload(&plain, rows, cols).unwrap();
                let chain = reference(ReduceOp::Sum, Axis::Cols, &plain, rows, cols);
                let split = reference_split(ReduceOp::Sum, &plain, rows, cols);
                // One row's two orders may round to the same bits; many rows' do not all.
                if rows > 1 {
                    assert_ne!(bits(&chain), bits(&split), "the control: two orders");
                }
                for (reorder, want) in [(false, &chain), (true, &split)] {
                    let y = s
                        .reduce_in(&a, ReduceOp::Sum, Axis::Cols, None, reorder)
                        .unwrap();
                    assert_eq!(
                        bits(&s.download(&y).unwrap()),
                        bits(want),
                        "{units} units, the sum of [{rows}, {cols}], reorder {reorder}"
                    );
                    s.free(y).unwrap();
                }
                for (r, got) in split.iter().enumerate() {
                    let row = &plain[r * cols..(r + 1) * cols];
                    let exact: f64 = row.iter().map(|&v| f64::from(v)).sum();
                    let bound = split_depth(cols) as f64 * f64::powi(2.0, -24) * exact;
                    assert!((f64::from(*got) - exact).abs() <= bound, "row {r}");
                }
                // A softmax's clamps, one below every result and one above.
                for min in [f32::MIN_POSITIVE, 1e6] {
                    let then = Some((kind_sfpu::CLAMP_MIN, min.to_bits()));
                    for (op, model) in [
                        (
                            ReduceOp::Max,
                            &reference(ReduceOp::Max, Axis::Cols, &plain, rows, cols),
                        ),
                        (ReduceOp::Sum, &split),
                    ] {
                        let y = s.reduce_in(&a, op, Axis::Cols, then, true).unwrap();
                        let want: Vec<f32> = model.iter().map(|v| v.max(min)).collect();
                        assert_eq!(
                            bits(&s.download(&y).unwrap()),
                            bits(&want),
                            "{units} units, {op:?} of [{rows}, {cols}] clamped at {min:e}"
                        );
                        s.free(y).unwrap();
                    }
                }
                s.free(a).unwrap();
            }
        });
    }
}

/// The largest value in each chunk in turn, and in the row's last column.
#[test]
fn every_chunk_reaches_the_result() {
    with_units(4, |s| {
        let plain = fractions(3, LONG);
        for at in (5..LONG).step_by(32 * ROW_CHUNK).chain([LONG - 1]) {
            let mut v = plain.clone();
            v[at] = 9.0;
            let a = s.upload(&v, 1, LONG).unwrap();
            let y = s.reduce(&a, ReduceOp::Max, Axis::Cols).unwrap();
            assert_eq!(s.download(&y).unwrap(), [9.0], "at column {at}");
            s.free(y).unwrap();
            s.free(a).unwrap();
        }
    });
}

/// Heads, keys and their width of the attention below.
const HEADS: usize = 2;
const KEYS: usize = 7400;
const DIM: usize = 32;

fn attend<B: burn::tensor::backend::Backend>(q: Tensor<B, 4>, d: &B::Device) -> Tensor<B, 4> {
    let of = |seed: u64| {
        Tensor::<B, 4>::from_data(
            TensorData::new(fractions(seed, HEADS * KEYS * DIM), [1, HEADS, KEYS, DIM]),
            d,
        )
    };
    module::attention(q, of(11), of(12), None, None, Default::default())
}

fn query<B: burn::tensor::backend::Backend>(d: &B::Device) -> Tensor<B, 4> {
    Tensor::from_data(
        TensorData::new(fractions(10, HEADS * DIM), [1, HEADS, 1, DIM]),
        d,
    )
}

#[test]
fn a_captured_attention_splits_its_softmax_as_its_contract_allows() {
    let want = attend::<Flex>(query(&FlexDevice), &FlexDevice)
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    with_device(Config::default(), |d| {
        for (numerics, halves) in [(Numerics::Reference, 1), (Numerics::Performance, 2)] {
            let q = query::<Tt>(&d);
            let input = burn_tt::resolve_float_tensor(&q.clone().into_primitive().tensor());
            let (trace, out) = with_numerics(numerics, || {
                burn_tt::TracedInference::capture(&[&input], || {
                    vec![burn_tt::resolve_float_tensor(
                        &attend::<Tt>(q.clone(), &d).into_primitive().tensor(),
                    )]
                })
                .unwrap()
            });
            let split: usize = trace
                .ops()
                .unwrap()
                .iter()
                .map(|o| o.what.matches("reduce partial gather").count())
                .sum();
            assert_eq!(split, halves, "{numerics:?}: split reductions in the trace");
            let got = out[0].as_f32().unwrap().to_vec();
            // The output is a mean of values in [0, 1) weighted by the softmax. The products read
            // each operand in TF32 (10 mantissa bits, truncated): the scores, at most
            // `DIM / sqrt(DIM)`, move by at most `d`, the weights by a factor within `e^(2 d)`, the
            // mean by two more truncations. Then `EXP` twice, and the sums over the keys, three a
            // side, each within `KEYS u`.
            let trunc = f64::powi(2.0, -10);
            let d = 2.0 * trunc * (DIM as f64).sqrt();
            let bound = ((2.0 * d).exp() - 1.0)
                + 2.0 * trunc
                + 2.0 * EXP_BOUND
                + 6.0 * KEYS as f64 * f64::powi(2.0, -24);
            let mut worst = 0.0f64;
            for (g, w) in got.iter().zip(&want) {
                worst = worst.max((f64::from(*g) - f64::from(*w)).abs());
            }
            println!("MEASURE {numerics:?}: worst {worst:e} of {bound:e} against burn-flex");
            assert!(worst <= bound, "{numerics:?}: {worst:e} > {bound:e}");
        }

        // A sum on its own, bit for bit the contract's order on the stream's thread.
        // The first data whose two orders round apart, or the contracts could not be told apart.
        let v = (21..)
            .map(|seed| fractions(seed, LONG))
            .find(|v| {
                bits(&reference(ReduceOp::Sum, Axis::Cols, v, 1, LONG))
                    != bits(&reference_split(ReduceOp::Sum, v, 1, LONG))
            })
            .unwrap();
        for (numerics, want) in [
            (
                Numerics::Reference,
                reference(ReduceOp::Sum, Axis::Cols, &v, 1, LONG),
            ),
            (
                Numerics::Performance,
                reference_split(ReduceOp::Sum, &v, 1, LONG),
            ),
        ] {
            let x = Tensor::<Tt, 2>::from_data(TensorData::new(v.clone(), [1, LONG]), &d);
            let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
            let (_trace, out) = with_numerics(numerics, || {
                burn_tt::TracedInference::capture(&[&input], || {
                    vec![burn_tt::resolve_float_tensor(
                        &x.clone().sum_dim(1).into_primitive().tensor(),
                    )]
                })
                .unwrap()
            });
            assert_eq!(bits(out[0].as_f32().unwrap()), bits(&want), "{numerics:?}");
        }

        // An integer sum is exact in any order: the mask's visible count in a decode step.
        let v: Vec<i32> = (0..LONG as i32).map(|i| i % 1000 - 300).collect();
        let t = Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(v.clone(), [1, LONG]), &d);
        let got = t.sum_dim(1).into_data().to_vec::<i32>().unwrap();
        assert_eq!(got, [v.iter().sum::<i32>()]);
    });
}
