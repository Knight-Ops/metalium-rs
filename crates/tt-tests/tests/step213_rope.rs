//! Rotary position embedding as one op (`burn_tt::rope`, `Session::rope`; `docs/guide/kernel-fusion.md`):
//! `x cos + rotate_half(x) sin` in one job a run of tiles, `rotate_half` read as `x`'s
//! own tiles across each head's halves, where the composition was a `cat` copy, a product and
//! `MUL_ADD` (burn-fusion's block ends at the `cat`, so no fuser saw the three together).
//!
//! The claims, on `TtBackend` and on `Tt` (burn-fusion, where it runs as a custom operation):
//! - **Bit for bit the composition** (`x * cos + cat(x2, x1) * sin`, `Rope::apply`'s), for `q` and
//!   `k` read as views of a projection row as `Llama` makes them, a plain `[1, heads, t, d]`
//!   tensor, `head_dim` 64 and 128, one position and a chunk of four, nine heads and 32, over
//!   full-mantissa values, signed zeros, subnormals and large values. `head_dim` 32 (halves of 16
//!   columns) composes, the same bits.
//! - **One op where `q` and `k` are a projection's views** (`burn_tt::rope_count`, which also
//!   sees `Tt`'s fusion stream, run off the caller's thread); a plain `[1, heads, t, d]` (heads as
//!   rows, whose tables would need a row broadcast) composes, the same bits.
//! - **A batch of sequences** (`[n, heads, 1, d]` from an `[n, 1, width]` projection, a batched
//!   decode step's): with one table row a sequence (`Rope::each`, `[n, 1, 1, d]`, each sequence at
//!   its own position) one op, bit for bit the composition, so no sequence takes another's row;
//!   with one row for every sequence (`Rope::at`, `[1, 1, 1, d]`, a row broadcast) it composes,
//!   the same bits.
//! - **A batch of prompts' chunks** (`[n, heads, t, d]` from an `[n, t, width]` projection, a
//!   chunk of several prompts at one start, W3): one `[1, 1, t, d]` table for every sequence, the
//!   same bits as the composition; one op where `t` is whole tile rows.
//! - **Natively:** nothing staged or computed on the host (`TtBackend`'s report).
//!
//! Negative control: the tables swapped give other bits.

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};
use burn_tt::{Tt, TtBackend};
use tt_models::rope::Rope;
use tt_tests::burn_device::{assert_native_model, with_device, Config};

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 53 {
                3 => -0.0,
                7 => f32::from_bits(0x0000_0042),
                11 => 3.0e30,
                _ => ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0,
            }
        })
        .collect()
}

fn bits<B: Backend>(t: Tensor<B, 4>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// `x * cos + cat(x2, x1) * sin`, as Burn ops.
fn composed<B: Backend>(x: Tensor<B, 4>, cos: Tensor<B, 4>, sin: Tensor<B, 4>) -> Tensor<B, 4> {
    let [n, h, t, d] = x.dims();
    let x1 = x.clone().slice([0..n, 0..h, 0..t, 0..d / 2]);
    let x2 = x.clone().slice([0..n, 0..h, 0..t, d / 2..d]);
    x * cos + Tensor::cat(vec![x2, x1], 3) * sin
}

/// The rope tables at `t` positions from 5, as `Llama` selects them.
fn tables<B: Backend>(t: usize, d: usize, device: &B::Device) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let table = Rope::<B>::table(128, d, 10_000.0, burn::tensor::DType::F32, device);
    let at = Tensor::<B, 1, Int>::from_data(
        TensorData::new((5..5 + t as i32).collect::<Vec<_>>(), [t]),
        device,
    );
    table.at(at).tables()
}

/// `heads` heads of `d` from a `[1, t, width]` projection, as `Llama`'s `heads` views them.
fn heads<B: Backend>(row: &Tensor<B, 3>, first: usize, heads: usize, d: usize) -> Tensor<B, 4> {
    let [n, t, _] = row.dims();
    row.clone()
        .slice([0..n, 0..t, first..first + heads * d])
        .reshape([n, t, heads, d])
        .swap_dims(1, 2)
}

fn check<B: Backend>(
    what: &str,
    x: Tensor<B, 4>,
    cos: Tensor<B, 4>,
    sin: Tensor<B, 4>,
    native: bool,
) {
    let want = bits(composed(x.clone(), cos.clone(), sin.clone()));
    let before = burn_tt::rope_count();
    let got = bits(burn_tt::rope(&x, &cos, &sin).expect("rope"));
    let ran = burn_tt::rope_count() > before;
    assert_eq!(got, want, "{what}: the composition's bits");
    assert_eq!(ran, native, "{what}: the native op ran");
    let other = bits(burn_tt::rope(&x, &sin, &cos).unwrap());
    assert_ne!(other, want, "{what}: the tables swapped");
}

fn cases<B: Backend>(device: &B::Device) {
    for (d, native) in [(64usize, true), (128, true), (32, false)] {
        for t in [1usize, 4] {
            for (h, kv) in [(9usize, 3usize), (32, 32)] {
                let width = (h + 2 * kv) * d;
                let row = Tensor::<B, 3>::from_data(
                    TensorData::new(values((d * 7 + t * 3 + h) as u64, t * width), [1, t, width]),
                    device,
                );
                let _ = (row.clone() * 1.0).sum().into_data();
                let (cos, sin) = tables::<B>(t, d, device);
                let what =
                    |x: &str| format!("{x}, head_dim {d}, {t} positions, {h} heads over {kv}");
                check(
                    &what("q of a projection"),
                    heads(&row, 0, h, d),
                    cos.clone(),
                    sin.clone(),
                    native,
                );
                check(
                    &what("k of a projection"),
                    heads(&row, h * d, kv, d),
                    cos.clone(),
                    sin.clone(),
                    native,
                );
                let plain = Tensor::<B, 4>::from_data(
                    TensorData::new(values(99, h * t * d), [1, h, t, d]),
                    device,
                );
                // Heads as rows of their own: the tables would need a row broadcast, composed.
                check(&what("a plain tensor"), plain, cos, sin, false);
            }
        }
    }
}

/// A batched decode step's `q` and `k`: `n` sequences' rows of one projection, each sequence at
/// its own position (distinct, so a table row applied to the wrong sequence changes bits).
fn batched_cases<B: Backend>(device: &B::Device) {
    for d in [64usize, 128] {
        for n in [5usize, 32] {
            let (h, kv) = (9usize, 3usize);
            let width = (h + 2 * kv) * d;
            let row = Tensor::<B, 3>::from_data(
                TensorData::new(values((d + n) as u64, n * width), [n, 1, width]),
                device,
            );
            let _ = (row.clone() * 1.0).sum().into_data();
            let table = Rope::<B>::table(64, d, 10_000.0, burn::tensor::DType::F32, device);
            let positions = Tensor::<B, 1, Int>::from_data(
                TensorData::new((0..n as i32).map(|b| (b * 7 + 3) % 64).collect(), [n]),
                device,
            );
            let (cos, sin) = table.each(positions).tables();
            assert_eq!(cos.dims(), [n, 1, 1, d]);
            let what = |x: &str| format!("{x}, head_dim {d}, {n} sequences, {h} heads over {kv}");
            check(
                &what("q of a batch, a row a sequence"),
                heads(&row, 0, h, d),
                cos.clone(),
                sin.clone(),
                true,
            );
            check(
                &what("k of a batch, a row a sequence"),
                heads(&row, h * d, kv, d),
                cos,
                sin,
                true,
            );
            // One position's row for every sequence: a row broadcast, composed.
            let (cos, sin) = table
                .at(Tensor::<B, 1, Int>::from_data(
                    TensorData::new(vec![9], [1]),
                    device,
                ))
                .tables();
            check(
                &what("k of a batch, one row for all"),
                heads(&row, h * d, kv, d),
                cos,
                sin,
                false,
            );
        }
    }
}

/// A batched prefill chunk's `q` and `k`: `n` prompts' `t` rows each of one projection, every
/// sequence at the same positions, so one `[1, 1, t, d]` table serves them all.
fn batched_chunk_cases<B: Backend>(device: &B::Device) {
    for d in [64usize, 128] {
        for (n, t, native) in [(3usize, 64usize, true), (5, 4, false)] {
            let (h, kv) = (9usize, 3usize);
            let width = (h + 2 * kv) * d;
            let row = Tensor::<B, 3>::from_data(
                TensorData::new(values((d + n + t) as u64, n * t * width), [n, t, width]),
                device,
            );
            let _ = (row.clone() * 1.0).sum().into_data();
            let (cos, sin) = tables::<B>(t, d, device);
            assert_eq!(cos.dims(), [1, 1, t, d]);
            let what = |x: &str| {
                format!("{x}, head_dim {d}, {n} sequences of {t} rows, {h} heads over {kv}")
            };
            check(
                &what("q of a batch's chunks"),
                heads(&row, 0, h, d),
                cos.clone(),
                sin.clone(),
                native,
            );
            check(
                &what("k of a batch's chunks"),
                heads(&row, h * d, kv, d),
                cos,
                sin,
                native,
            );
        }
    }
}

#[test]
fn rope_is_the_composition_bit_for_bit_on_tt_backend() {
    with_device(Config::default(), |d| {
        let ((), report) = burn_tt::with_report(|| {
            cases::<TtBackend>(&d);
            batched_cases::<TtBackend>(&d);
            batched_chunk_cases::<TtBackend>(&d);
        });
        assert_native_model(&report);
    });
}

#[test]
fn rope_is_the_composition_bit_for_bit_on_tt() {
    with_device(Config::default(), |d| {
        cases::<Tt>(&d);
        batched_cases::<Tt>(&d);
        batched_chunk_cases::<Tt>(&d);
    });
}
