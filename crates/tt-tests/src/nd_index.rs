//! Data, host models and checks of the ops that index over several axes (`gather_nd`, `scatter_nd`).

use burn::tensor::{Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{TtBackend, TtDevice};

use crate::burn_device::assert_native_model;
use crate::data::{float_data, lcg};

pub const SPECIALS: [u32; 14] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x8000_0001,
    0x007f_ffff,
    0x0080_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc1_2345,
    0xffc5_4321,
    0x7f80_0001,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x3f80_0000,
];

/// Every third word a special (signed zero, subnormal, infinity, NaN payload,
/// extreme), the rest random normals.
pub fn float_words(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            let w = lcg(&mut s);
            if i % 3 == 0 {
                SPECIALS[w as usize % SPECIALS.len()]
            } else {
                normal(w)
            }
        })
        .collect()
}

/// A normal number with exponent in 2^-7 .. 2^8 and a random sign and mantissa.
pub fn normal(w: u64) -> u32 {
    let exponent = 120 + (w >> 24) as u32 % 16;
    (((w >> 9) as u32 & 1) << 31) | (exponent << 23) | (w as u32 & 0x7f_ffff)
}

/// `n` of [`normal`].
pub fn normal_words(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed | 1;
    (0..n).map(|_| normal(lcg(&mut s))).collect()
}

/// Words with the signed extremes and neighbours a float image cannot separate.
pub fn int_words(n: usize, seed: u64) -> Vec<i32> {
    let table = [
        i32::MIN,
        i32::MAX,
        1 << 24,
        (1 << 24) + 1,
        -(1 << 24) - 1,
        0,
        -1,
        1,
        0x7fff_ff00,
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            let w = lcg(&mut s);
            if i % 2 == 0 {
                table[w as usize % table.len()]
            } else {
                (w as u32).wrapping_mul(0x9e37_79b9) as i32
            }
        })
        .collect()
}

/// Small integers whose sums never overflow (Flex's integer `+=` panics on overflow
/// in debug builds).
pub fn small_ints(n: usize, seed: u64) -> Vec<i32> {
    let mut s = seed | 1;
    (0..n).map(|_| lcg(&mut s) as i32 % 100 - 50).collect()
}

/// `n` index tuples of `k` coordinates in range: the all-zero tuple, the last
/// element, then random ones; with `duplicates`, every odd tuple from the third on
/// repeats an earlier one.
pub fn tuples(shape: &[usize], k: usize, n: usize, seed: u64, duplicates: bool) -> Vec<i32> {
    let mut s = seed | 1;
    let mut out: Vec<i32> = Vec::new();
    for t in 0..n {
        let tuple: Vec<i32> = if t == 0 {
            vec![0; k]
        } else if t == 1 {
            (0..k).map(|j| shape[j] as i32 - 1).collect()
        } else if duplicates && t % 2 == 1 {
            let e = lcg(&mut s) as usize % t;
            out[e * k..e * k + k].to_vec()
        } else {
            (0..k)
                .map(|j| (lcg(&mut s) as usize % shape[j]) as i32)
                .collect()
        };
        out.extend(tuple);
    }
    out
}

// ---------------------------------------------------------------- host reference

/// The `[P]` row of every tuple: `sum_j i_j * stride_j`, strides of the first `k`
/// axes. With `swapped` the strides are in the wrong order (the negative control).
pub fn rows_of(shape: &[usize], k: usize, tuples: &[i32], swapped: bool) -> Vec<usize> {
    let mut stride = vec![1usize; k];
    for j in (0..k.saturating_sub(1)).rev() {
        stride[j] = stride[j + 1] * shape[j + 1];
    }
    if swapped {
        stride.reverse();
    }
    let p: usize = shape[..k].iter().product();
    tuples
        .chunks(k)
        .map(|t| {
            t.iter()
                .zip(&stride)
                .map(|(&i, &s)| i as usize * s)
                .sum::<usize>()
                % p
        })
        .collect()
}

pub fn ref_gather<T: Copy>(data: &[T], rest: usize, rows: &[usize]) -> Vec<T> {
    rows.iter()
        .flat_map(|&r| data[r * rest..(r + 1) * rest].iter().copied())
        .collect()
}

/// `data` with `values[t]` combined into row `rows[t]` for `t` in index order.
/// `first_wins` keeps the first write of a row (the negative control), `reverse`
/// applies the tuples last to first.
pub fn ref_scatter<T: Copy>(
    data: &[T],
    rest: usize,
    rows: &[usize],
    values: &[T],
    first_wins: bool,
    reverse: bool,
    f: impl Fn(T, T) -> T,
) -> Vec<T> {
    let mut out = data.to_vec();
    let mut written = vec![false; data.len() / rest];
    let order: Vec<usize> = if reverse {
        (0..rows.len()).rev().collect()
    } else {
        (0..rows.len()).collect()
    };
    for t in order {
        let r = rows[t];
        if first_wins && written[r] {
            continue;
        }
        written[r] = true;
        for c in 0..rest {
            out[r * rest + c] = f(out[r * rest + c], values[t * rest + c]);
        }
    }
    out
}

pub fn has_duplicates(rows: &[usize]) -> bool {
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).any(|w| w[0] == w[1])
}

// ---------------------------------------------------------------- tensors

pub fn tt_float<const D: usize>(
    d: &TtDevice,
    bits: &[u32],
    shape: [usize; D],
) -> Tensor<TtBackend, D> {
    Tensor::<TtBackend, D>::from_data(TensorData::new(float_data(bits), shape), d).to_device(d)
}

pub fn tt_int<const D: usize>(
    d: &TtDevice,
    values: &[i32],
    shape: [usize; D],
) -> Tensor<TtBackend, D, Int> {
    Tensor::<TtBackend, D, Int>::from_data(TensorData::new(values.to_vec(), shape), d).to_device(d)
}

/// Indices computed on the device, as a model's would be.
pub fn tt_indices<const M: usize>(
    d: &TtDevice,
    values: &[i32],
    shape: [usize; M],
) -> Tensor<TtBackend, M, Int> {
    let t = Tensor::<TtBackend, M, Int>::from_data(TensorData::new(values.to_vec(), shape), d)
        .add_scalar(0);
    assert!(t.clone().into_primitive().computed_on_device());
    t
}

pub fn is_resident<const D: usize>(t: &Tensor<TtBackend, D>) -> bool {
    let TensorPrimitive::Float(p) = t.clone().into_primitive() else {
        unreachable!()
    };
    p.computed_on_device()
}

/// The op ran natively, on the card, moving nothing across PCIe.
pub fn assert_resident(report: &burn_tt::Report, name: &str) {
    assert_native_model(report);
    let op = report
        .op(name)
        .unwrap_or_else(|| panic!("{name} was not reported"));
    assert_eq!((op.downloads, op.staged, op.on_host), (0, 0, 0), "{name}");
    assert!(op.on_device > 0, "{name} did no device work");
}

pub fn out_shape(shape: &[usize], idx_shape: &[usize]) -> Vec<usize> {
    let k = idx_shape[idx_shape.len() - 1];
    let mut out = idx_shape[..idx_shape.len() - 1].to_vec();
    out.extend_from_slice(&shape[k..]);
    out
}
