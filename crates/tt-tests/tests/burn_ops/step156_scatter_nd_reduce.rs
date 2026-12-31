//! `float/int_scatter_nd` with a `Mul`, `Min` or `Max` reduction, on the device.
//!
//! Found by Burn's own backend tests (`burn-tt-conformance`: 26 tests, the `scatter_nd_{mul,min,max}`
//! family and their gradients under both autodiff binaries): these three were refused by name as
//! "duplicates undefined". The refusal was a deferral. The `Assign` path already applies the index
//! tuples one at a time in index order, so the same loop folds a duplicate row the way Flex's
//! sequential update does: `Mul` replaces the row by `current * value`, `Min` / `Max` replace an
//! element only when `value < current` (`value > current`) holds.
//!
//! Oracles, independent of the implementation:
//!
//! * the host definition, applied tuple by tuple in index order over raw words;
//! * Flex for the same inputs. `Min`/`Max` only compare and move, so Flex equals the device bit for
//!   bit over every special (signed zeros, subnormals, infinities, NaN payloads, extremes). Float
//!   `Mul` is held to the specification's `SFPMAD` multiply (`tt_isa::numerics::mul_bh`) chained in
//!   index order, because that is the arithmetic the device runs; on ordinary normals Flex's IEEE
//!   `*=` agrees bit for bit, and the gate says so. I32 `Mul` wraps modulo 2^32: the host reference
//!   uses `wrapping_mul`, Flex is compared on products that cannot overflow.
//!
//! Negative controls, each asserted to differ from the device's result on the gate's data: `Min`/`Max`
//! with `<=`/`>=` (a `-0.0` over `+0.0` replaces), with a NaN allowed to replace, and with the first
//! writer winning; `Mul` with the first tuple only and with a skipped duplicate.
use burn::tensor::{IndexingUpdateOp, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{tensor_traffic, TtDevice};
use tt_isa::numerics;
use tt_tests::burn_device::{with_device, Config};
use tt_tests::compare::bits_of;
use tt_tests::data::float_data;
use tt_tests::nd_index::{
    assert_resident, float_words, has_duplicates, int_words, is_resident, normal_words, out_shape,
    ref_scatter, rows_of, small_ints, tt_float, tt_indices, tt_int, tuples,
};

// ---------------------------------------------------------------- the reductions

#[derive(Clone, Copy, Debug)]
enum Op {
    Mul,
    Min,
    Max,
}

impl Op {
    fn burn(self) -> IndexingUpdateOp {
        match self {
            Op::Mul => IndexingUpdateOp::Mul,
            Op::Min => IndexingUpdateOp::Min,
            Op::Max => IndexingUpdateOp::Max,
        }
    }
}

/// What the device does to one float element, as the specification defines it.
fn float_model(op: Op, cur: u32, v: u32) -> u32 {
    let (c, x) = (f32::from_bits(cur), f32::from_bits(v));
    match op {
        Op::Mul => numerics::mul_bh(cur, v),
        Op::Min => {
            if x < c {
                v
            } else {
                cur
            }
        }
        Op::Max => {
            if x > c {
                v
            } else {
                cur
            }
        }
    }
}

/// Plausible wrong `Min`/`Max`, which the ties test must tell from the right one: `0` lets a tie
/// replace (`<=`, `>=`), `1` lets a NaN value replace (`!(x >= c)`, `!(x <= c)`). The negated
/// comparisons are the point: they differ from `x < c` exactly when a NaN is involved.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn float_mutation(op: Op, which: usize, cur: u32, v: u32) -> u32 {
    let (c, x) = (f32::from_bits(cur), f32::from_bits(v));
    let replaces = match (op, which) {
        (Op::Min, 0) => x <= c,
        (Op::Max, 0) => x >= c,
        (Op::Min, _) => !(x >= c),
        (Op::Max, _) => !(x <= c),
        (Op::Mul, _) => unreachable!("only Min and Max have these mutations"),
    };
    if replaces {
        v
    } else {
        cur
    }
}

fn int_model(op: Op, cur: i32, v: i32) -> i32 {
    match op {
        Op::Mul => cur.wrapping_mul(v),
        Op::Min => cur.min(v),
        Op::Max => cur.max(v),
    }
}

fn run_float<const D: usize, const M: usize, const DV: usize>(
    d: &TtDevice,
    shape: [usize; D],
    idx_shape: [usize; M],
    seed: u64,
    op: Op,
) {
    let k = idx_shape[M - 1];
    let n: usize = idx_shape[..M - 1].iter().product();
    let rest: usize = shape[k..].iter().product();
    let count: usize = shape.iter().product();
    let vshape: [usize; DV] = out_shape(&shape, &idx_shape).try_into().unwrap();
    for ordinary in [false, true] {
        let (bits, vbits) = if ordinary {
            (
                normal_words(count, seed),
                normal_words(n * rest, seed + 100),
            )
        } else {
            (float_words(count, seed), float_words(n * rest, seed + 100))
        };
        let tup = tuples(&shape, k, n, seed, true);
        let rows = rows_of(&shape, k, &tup, false);
        assert!(has_duplicates(&rows), "the gate needs duplicate rows");
        let want = ref_scatter(&bits, rest, &rows, &vbits, false, false, |c, v| {
            float_model(op, c, v)
        });
        // Controls. `Assign` ignores the current value; `Mul` also differs from a fold that
        // skips the duplicates (the first writer of a row only). `Min`/`Max` do not depend on
        // the order of non-tied values, so the duplicate control for them is in the ties test.
        // (On the special-laden pass a row may hold only infinities and NaNs, which nothing
        // replaces; there Flex is the oracle, and the controls are asserted on the normals.)
        if ordinary {
            let assign = ref_scatter(&bits, rest, &rows, &vbits, false, false, |_, v| v);
            assert_ne!(want, assign, "negative control: Assign, {op:?}");
            assert_ne!(want, bits, "negative control: nothing applied, {op:?}");
        }
        if matches!(op, Op::Mul) {
            let first = ref_scatter(&bits, rest, &rows, &vbits, true, false, |c, v| {
                float_model(op, c, v)
            });
            assert_ne!(want, first, "negative control: first writer only, {op:?}");
        }
        let x = tt_float(d, &bits, shape);
        let v = tt_float(d, &vbits, vshape);
        let i = tt_indices(d, &tup, idx_shape);
        let before = tensor_traffic();
        let (y, report) = burn_tt::with_report(|| {
            x.clone()
                .scatter_nd::<M, DV>(i.clone(), v.clone(), op.burn())
        });
        assert_resident(&report, "float_scatter_nd");
        assert_eq!(tensor_traffic().downloads, before.downloads);
        assert!(is_resident(&y));
        assert_eq!(y.dims(), shape);
        let got = bits_of(y);
        assert_eq!(got, want, "float {op:?} {shape:?} ordinary={ordinary}");
        // Flex: bit for bit for the comparisons over every special; for Mul on ordinary
        // normals, where the device's multiply is the IEEE one.
        if ordinary || !matches!(op, Op::Mul) {
            let flex = Tensor::<Flex, D>::from_data(
                TensorData::new(float_data(&bits), shape),
                &FlexDevice,
            )
            .scatter_nd::<M, DV>(
                Tensor::<Flex, M, Int>::from_data(TensorData::new(tup, idx_shape), &FlexDevice),
                Tensor::<Flex, DV>::from_data(
                    TensorData::new(float_data(&vbits), vshape),
                    &FlexDevice,
                ),
                op.burn(),
            );
            assert_eq!(
                bits_of(flex),
                got,
                "Flex is the oracle: {op:?} {shape:?} ordinary={ordinary}"
            );
        }
    }
}

fn run_int<const D: usize, const M: usize, const DV: usize>(
    d: &TtDevice,
    shape: [usize; D],
    idx_shape: [usize; M],
    seed: u64,
    op: Op,
) {
    let k = idx_shape[M - 1];
    let n: usize = idx_shape[..M - 1].iter().product();
    let rest: usize = shape[k..].iter().product();
    let count: usize = shape.iter().product();
    let vshape: [usize; DV] = out_shape(&shape, &idx_shape).try_into().unwrap();
    // Full-width words for the device (a product wraps modulo 2^32); Flex only on small ones.
    for small in [false, true] {
        let (values, vv) = if small {
            (small_ints(count, seed), small_ints(n * rest, seed + 100))
        } else {
            (int_words(count, seed), int_words(n * rest, seed + 100))
        };
        let tup = tuples(&shape, k, n, seed, true);
        let rows = rows_of(&shape, k, &tup, false);
        assert!(has_duplicates(&rows), "the gate needs duplicate rows");
        let want = ref_scatter(&values, rest, &rows, &vv, false, false, |c, v| {
            int_model(op, c, v)
        });
        if matches!(op, Op::Mul) {
            let first = ref_scatter(&values, rest, &rows, &vv, true, false, |c, v| {
                int_model(op, c, v)
            });
            assert_ne!(want, first, "negative control: first writer only, {op:?}");
        }
        let assign = ref_scatter(&values, rest, &rows, &vv, false, false, |_, v| v);
        assert_ne!(want, assign, "negative control: Assign, {op:?}");
        assert_ne!(want, values, "negative control: nothing applied, {op:?}");
        let (x, v) = (tt_int(d, &values, shape), tt_int(d, &vv, vshape));
        let i = tt_indices(d, &tup, idx_shape);
        let before = tensor_traffic();
        let (y, report) = burn_tt::with_report(|| {
            x.clone()
                .scatter_nd::<M, DV>(i.clone(), v.clone(), op.burn())
        });
        assert_resident(&report, "int_scatter_nd");
        assert_eq!(tensor_traffic().downloads, before.downloads);
        assert!(y.clone().into_primitive().computed_on_device());
        let got = y.into_data().to_vec::<i32>().unwrap();
        assert_eq!(got, want, "int {op:?} {shape:?} small={small}");
        if small || !matches!(op, Op::Mul) {
            let flex =
                Tensor::<Flex, D, Int>::from_data(TensorData::new(values, shape), &FlexDevice)
                    .scatter_nd::<M, DV>(
                        Tensor::<Flex, M, Int>::from_data(
                            TensorData::new(tup, idx_shape),
                            &FlexDevice,
                        ),
                        Tensor::<Flex, DV, Int>::from_data(
                            TensorData::new(vv, vshape),
                            &FlexDevice,
                        ),
                        op.burn(),
                    );
            assert_eq!(
                flex.into_data().convert::<i32>().to_vec::<i32>().unwrap(),
                got,
                "Flex is the oracle: {op:?} {shape:?}"
            );
        }
    }
}

const OPS: [Op; 3] = [Op::Mul, Op::Min, Op::Max];

#[test]
fn float_scatter_nd_reductions_fold_duplicates_in_index_order() {
    with_device(Config::default(), |d| {
        for (s, op) in OPS.into_iter().enumerate() {
            let s = s as u64 * 10;
            run_float::<3, 3, 3>(&d, [3, 4, 5], [2, 3, 2], 61 + s, op);
            run_float::<2, 2, 2>(&d, [35, 3], [6, 1], 62 + s, op);
            run_float::<1, 2, 1>(&d, [37], [9, 1], 63 + s, op);
            run_float::<4, 2, 2>(&d, [2, 3, 5, 7], [4, 3], 64 + s, op);
        }
    });
}

#[test]
fn int_scatter_nd_reductions_fold_duplicates_in_index_order() {
    with_device(Config::default(), |d| {
        for (s, op) in OPS.into_iter().enumerate() {
            let s = s as u64 * 10;
            run_int::<3, 3, 3>(&d, [3, 4, 5], [2, 3, 2], 71 + s, op);
            run_int::<2, 2, 2>(&d, [35, 3], [6, 1], 72 + s, op);
            run_int::<1, 2, 1>(&d, [37], [9, 1], 73 + s, op);
        }
    });
}

/// The cases random data may not reach: a tie between `-0.0` and `+0.0`, NaN on either side, a
/// subnormal against zero, infinities. One row of four elements, written by one tuple at a time.
#[test]
fn min_max_ties_nans_and_zeros_follow_the_comparison() {
    const Z: u32 = 0x0000_0000;
    const NZ: u32 = 0x8000_0000;
    const SUB: u32 = 0x0000_0001;
    const NAN: u32 = 0x7fc0_0001;
    const INF: u32 = 0x7f80_0000;
    const ONE: u32 = 0x3f80_0000;
    // (data, value) pairs per element; every pair is one tuple into the same row.
    let data = [Z, NZ, NAN, SUB, ONE, INF, NAN, Z];
    let first = [NZ, Z, ONE, Z, NAN, NAN, NAN, SUB];
    let second = [NZ, NZ, NAN, NZ, INF, ONE, INF, NZ];
    with_device(Config::default(), |d| {
        for op in [Op::Min, Op::Max] {
            let mut want = data.to_vec();
            let mut tie = data.to_vec();
            let mut nan_replaces = data.to_vec();
            let mut first_only = data.to_vec();
            for c in 0..8 {
                first_only[c] = float_model(op, first_only[c], first[c]);
            }
            for pass in [&first, &second] {
                for c in 0..8 {
                    want[c] = float_model(op, want[c], pass[c]);
                    tie[c] = float_mutation(op, 0, tie[c], pass[c]);
                    nan_replaces[c] = float_mutation(op, 1, nan_replaces[c], pass[c]);
                }
            }
            assert_ne!(want, tie, "negative control: a tie replaces, {op:?}");
            assert_ne!(want, nan_replaces, "negative control: NaN replaces, {op:?}");
            assert_ne!(
                want, first_only,
                "negative control: first writer only, {op:?}"
            );
            let x = tt_float(&d, &data, [1, 8]);
            let v = tt_float(
                &d,
                &first.iter().chain(&second).copied().collect::<Vec<_>>(),
                [2, 8],
            );
            let i = tt_indices(&d, &[0, 0], [2, 1]);
            let y = x.scatter_nd::<2, 2>(i, v, op.burn());
            assert_eq!(bits_of(y), want, "{op:?}");
        }
    });
}
