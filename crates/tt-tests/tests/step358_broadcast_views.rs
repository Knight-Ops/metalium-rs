//! Read-in-place R1 (`docs/plans/compute-bound-prefill.md` Q12): Burn's `expand` of an F32 tensor
//! on the card is a view that moves nothing (`burn_tt`'s `Strided::broadcast`, a zero stride on
//! each repeated dimension). An element-wise op whose operand is such a view reads the tensor it
//! repeats as the kernel's own broadcast (a row, a column or a block of the other operand's
//! matrix); every other consumer makes the view a matrix by the copy `expand` always made.
//!
//! The claims:
//! - **Same bits.** `x op y.expand(shape)` equals the same op on the copy `expand` made before
//!   (forced here by a swap and its inverse, which make a broadcast view a matrix first), bit for
//!   bit, for a column (`[t, 1]`), a row (`[1, h]`), a block (`[1, 1, R, C]` against
//!   `[1, kv, R, C]`), a column that is itself a view (one column of `[t, n]`, Inkling's
//!   `attention_residual_rows`), the broadcast on either side of a commuting op, and on small
//!   integers the same as burn-flex.
//! - **No row list where the op broadcasts.** Those run no `broadcast/expand` gather.
//! - **Only what the op broadcasts is read so.** A row repeated down its neighbours (`[t, 1, h]`
//!   against `[t, n, h]`), a broadcast on the left of a subtraction, and a broadcast a product
//!   reads still take the copy, and still equal burn-flex.
//!
//! Watched failing: with `Strided::broadcast` keeping the source's stride on a repeated dimension,
//! every case fails (`step358`, 2026-12-19).

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use tt_tests::burn_device::{with_device, Config};

/// `n` floats in `[-scale, scale)`, integers if `whole`.
fn floats(seed: u64, n: usize, scale: f32, whole: bool) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale;
            if whole {
                x.round()
            } else {
                x
            }
        })
        .collect()
}

fn bits<B: burn::tensor::backend::Backend, const D: usize>(t: Tensor<B, D>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn tt<const D: usize>(v: &[f32], shape: [usize; D], d: &TtDevice) -> Tensor<TtBackend, D> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), d)
}

fn flex<const D: usize>(v: &[f32], shape: [usize; D]) -> Tensor<Flex, D> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), &FlexDevice)
}

/// `t` as the matrix `expand` copied before: a swap and its inverse make a broadcast view a
/// matrix (only a consumer that asks for the broadcast reads it where it lies).
fn copied<const D: usize>(t: Tensor<TtBackend, D>) -> Tensor<TtBackend, D> {
    t.swap_dims(0, 1).swap_dims(0, 1)
}

/// Whether `f` ran a broadcast's row gather.
fn expands<T>(f: impl FnOnce() -> T) -> (T, bool) {
    let (out, report) = burn_tt::with_report(f);
    let expanded = report.op("broadcast/expand").is_some_and(|s| s.jobs > 0);
    (out, expanded)
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Add,
    Mul,
    Sub,
}

fn apply<B: burn::tensor::backend::Backend, const D: usize>(
    op: Op,
    a: Tensor<B, D>,
    b: Tensor<B, D>,
) -> Tensor<B, D> {
    match op {
        Op::Add => a + b,
        Op::Mul => a * b,
        Op::Sub => a - b,
    }
}

/// One case: `x op y.expand(full)` (or `y.expand(full) op x` when `left`), rank 3, against the
/// copy and, on integers, burn-flex. Whether it ran a gather.
fn case(d: &TtDevice, op: Op, full: [usize; 3], small: [usize; 3], left: bool, seed: u64) -> bool {
    let n = full.iter().product();
    let m = small.iter().product();
    let mut gathered_any = false;
    for whole in [true, false] {
        let x = floats(seed, n, 29.0, whole);
        let y = floats(seed + 1, m, 29.0, whole);
        let run = |view: bool| {
            let e = tt(&y, small, d).expand(full);
            let e = if view { e } else { copied(e) };
            let xs = tt(&x, full, d);
            if left {
                apply(op, e, xs)
            } else {
                apply(op, xs, e)
            }
        };
        let what = format!("{op:?} {small:?} -> {full:?} left {left} whole {whole}");
        let (got, gathered) = expands(|| bits(run(true)));
        gathered_any |= gathered;
        assert_eq!(got, bits(run(false)), "{what}: against the copy");
        if whole {
            let e = flex(&y, small).expand(full);
            let xs = flex(&x, full);
            let want = bits(if left {
                apply(op, e, xs)
            } else {
                apply(op, xs, e)
            });
            assert_eq!(got, want, "{what}: against burn-flex");
        }
    }
    gathered_any
}

#[test]
fn a_broadcast_the_op_reads_as_its_own_is_never_copied() {
    with_device(Config::default(), |d| {
        let (t, h) = (64, 96);
        // A column, a row, both sides of a commuting op.
        for (i, op) in [Op::Add, Op::Mul].into_iter().enumerate() {
            let s = 100 * i as u64;
            assert!(
                !case(&d, op, [1, t, h], [1, t, 1], false, s),
                "{op:?} column"
            );
            assert!(
                !case(&d, op, [1, t, h], [1, t, 1], true, s + 10),
                "{op:?} column, left"
            );
            assert!(
                !case(&d, op, [1, t, h], [1, 1, h], false, s + 20),
                "{op:?} row"
            );
        }
        // A block: `[1, R, C]` repeated over a leading dimension of 4, `R` whole tiles.
        assert!(
            !case(&d, Op::Add, [4, 64, 40], [1, 64, 40], false, 7),
            "block"
        );
        assert!(
            !case(&d, Op::Sub, [1, t, h], [1, t, 1], false, 9),
            "column, subtraction"
        );
    })
}

#[test]
fn a_column_view_expanded_is_read_as_a_column() {
    // Inkling's `attention_residual_rows`: one column `q` of the scores' `[t, nq]`, expanded
    // to `[t, h]`, times a state.
    with_device(Config::default(), |d| {
        let (t, nq, h) = (128, 8, 64);
        for whole in [true, false] {
            let p = floats(3, t * nq, 11.0, whole);
            let s = floats(4, t * h, 11.0, whole);
            for q in [0, 3, 7] {
                let run = |view: bool| {
                    let col = tt(&p, [t, nq], &d).narrow(1, q, 1).expand([t, h]);
                    let col = if view { col } else { copied(col) };
                    col * tt(&s, [t, h], &d)
                };
                let (got, gathered) = expands(|| bits(run(true)));
                assert!(!gathered, "column {q}: gathered");
                assert_eq!(got, bits(run(false)), "column {q}: against the copy");
                if whole {
                    let want =
                        bits(flex(&p, [t, nq]).narrow(1, q, 1).expand([t, h]) * flex(&s, [t, h]));
                    assert_eq!(got, want, "column {q}: against burn-flex");
                }
            }
        }
    })
}

#[test]
fn a_broadcast_the_op_cannot_read_is_copied_as_before() {
    with_device(Config::default(), |d| {
        // A row repeated down its neighbours: neither a row, a column nor a block.
        assert!(
            case(&d, Op::Add, [32, 4, 64], [32, 1, 64], false, 21),
            "a row repeated down its neighbours ran no gather"
        );
        // A broadcast on the left of a subtraction: the kernel broadcasts its right operand only.
        assert!(
            case(&d, Op::Sub, [1, 64, 96], [1, 64, 1], true, 23),
            "a broadcast left of a subtraction ran no gather"
        );
        // A product's operand.
        let (k, n) = (64, 32);
        let a = floats(31, 64 * k, 5.0, true);
        let b = floats(32, 2 * k * n, 5.0, true);
        let got = bits(
            tt(&a, [1, 64, k], &d)
                .expand([2, 64, k])
                .matmul(tt(&b, [2, k, n], &d)),
        );
        let want = bits(
            flex(&a, [1, 64, k])
                .expand([2, 64, k])
                .matmul(flex(&b, [2, k, n])),
        );
        assert_eq!(got, want, "a broadcast read by a product");
    })
}

#[test]
fn a_flash_combines_weights_are_read_as_columns() {
    // Inkling's flash combine (`attention_sinks.rs`): block `j`'s weight `[bh, 1, t, 1]` expanded
    // to `[bh, 1, t, dv]` times block `j` of the partial outputs `o` (`[bh, nb, t, dv]`, narrowed),
    // summed over the blocks, then divided by the denominator expanded the same way.
    with_device(Config::default(), |d| {
        let (bh, nb, t, dv) = (3, 3, 64, 64);
        for whole in [true, false] {
            let o = floats(41, bh * nb * t * dv, 7.0, whole);
            let w = floats(42, nb * bh * t, 7.0, whole);
            let den: Vec<f32> = floats(43, bh * t, 7.0, whole)
                .into_iter()
                .map(|v| v.abs() + 1.0)
                .collect();
            let run = |view: bool| {
                let os = tt(&o, [bh, nb, t, dv], &d);
                let part = |j: usize| {
                    let wj =
                        tt(&w[j * bh * t..][..bh * t], [bh, 1, t, 1], &d).expand([bh, 1, t, dv]);
                    let wj = if view { wj } else { copied(wj) };
                    wj * os.clone().narrow(1, j, 1)
                };
                let sum = (1..nb).fold(part(0), |a, j| a + part(j));
                let den = tt(&den, [bh, 1, t, 1], &d).expand([bh, 1, t, dv]);
                let den = if view { den } else { copied(den) };
                sum / den
            };
            let (got, gathered) = expands(|| bits(run(true)));
            assert!(!gathered, "whole {whole}: gathered");
            assert_eq!(got, bits(run(false)), "whole {whole}: against the copy");
            if whole {
                let os = flex(&o, [bh, nb, t, dv]);
                let part = |j: usize| {
                    flex(&w[j * bh * t..][..bh * t], [bh, 1, t, 1]).expand([bh, 1, t, dv])
                        * os.clone().narrow(1, j, 1)
                };
                let sum = (1..nb).fold(part(0), |a, j| a + part(j));
                let want = bits(sum / flex(&den, [bh, 1, t, 1]).expand([bh, 1, t, dv]));
                assert_eq!(got, want, "against burn-flex");
            }
        }
    })
}

/// The broadcast's row-gather jobs `f` ran.
fn gathers<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let (out, report) = burn_tt::with_report(f);
    let jobs = report.op("broadcast/expand").map_or(0, |s| s.jobs);
    (out, jobs)
}

fn ints(seed: u64, n: usize, scale: f32) -> Vec<i32> {
    floats(seed, n, scale, true)
        .into_iter()
        .map(|v| v as i32)
        .collect()
}

fn tt_int<const D: usize>(
    v: &[i32],
    shape: [usize; D],
    d: &TtDevice,
) -> Tensor<TtBackend, D, burn::tensor::Int> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), d)
}

fn flex_int<const D: usize>(v: &[i32], shape: [usize; D]) -> Tensor<Flex, D, burn::tensor::Int> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), &FlexDevice)
}

fn int_values<B: burn::tensor::backend::Backend, const D: usize>(
    t: Tensor<B, D, burn::tensor::Int>,
) -> Vec<i64> {
    t.into_data().iter::<i64>().collect()
}

/// Integer and Boolean `expand`s are views as F32's are: a gated delta rule's causal mask (a
/// `[32, 32]` compare unsqueezed to `[1, 1, 32, 32]`, expanded over `[1, h, 32, 32]`) read by a
/// `mask_fill` as a block of whole tile rows, with no copy; the same bits as the copy and
/// burn-flex.
#[test]
fn an_integer_compares_mask_expanded_is_read_as_a_block() {
    with_device(Config::default(), |d| {
        let (h, c) = (6, 32);
        for whole in [true, false] {
            let x = floats(51, h * c * c, 9.0, whole);
            for offset in [0i64, 1] {
                let run = |view: bool| {
                    let index = Tensor::<TtBackend, 1, burn::tensor::Int>::arange(0..c as i64, &d);
                    let row = index.clone().reshape([c, 1]).expand([c, c]);
                    let col = index.reshape([1, c]).expand([c, c]);
                    let above = col.greater(row.sub_scalar(offset)).unsqueeze::<4>();
                    let above = above.expand([1, h, c, c]);
                    let above = if view {
                        above
                    } else {
                        above.swap_dims(0, 1).swap_dims(0, 1)
                    };
                    tt(&x, [1, h, c, c], &d).mask_fill(above, 0.0)
                };
                let what = format!("offset {offset} whole {whole}");
                let (got, jobs) = gathers(|| bits(run(true)));
                let (copy, copy_jobs) = gathers(|| bits(run(false)));
                assert_eq!(got, copy, "{what}: against the copy");
                assert!(
                    jobs < copy_jobs,
                    "{what}: the view ran {jobs} gather jobs, the copy {copy_jobs}"
                );
                let index = Tensor::<Flex, 1, burn::tensor::Int>::arange(0..c as i64, &FlexDevice);
                let above = index
                    .clone()
                    .reshape([1, c])
                    .expand([c, c])
                    .greater(index.reshape([c, 1]).expand([c, c]).sub_scalar(offset))
                    .unsqueeze::<4>()
                    .expand([1, h, c, c]);
                let want = bits(flex(&x, [1, h, c, c]).mask_fill(above, 0.0));
                assert_eq!(got, want, "{what}: against burn-flex");
            }
        }
    })
}

/// A cache's causal mask over a chunk (`kv_cache::chunk_write_within`'s `later`): the attended
/// positions `[1, len]` and the chunk's own `[c, 1]`, both expanded to `[c, len]` and compared.
/// Both views: one copy (the row's), the column read as the kernel's own. The rows (`c`) and the
/// columns (`len`) ragged, the compare then counted along each row (a reduction over the
/// padding) and summed against the mask made from copies and burn-flex.
#[test]
fn a_ragged_compare_of_two_integer_views_copies_one() {
    with_device(Config::default(), |d| {
        let (c, len) = (50, 70);
        let attended = ints(61, len, 40.0);
        let own = ints(62, c, 40.0);
        let run = |view: bool| {
            let a = tt_int(&attended, [1, len], &d)
                .add_scalar(1)
                .expand([c, len]);
            let o = tt_int(&own, [c, 1], &d).add_scalar(1).expand([c, len]);
            let (a, o) = if view {
                (a, o)
            } else {
                (
                    a.swap_dims(0, 1).swap_dims(0, 1),
                    o.swap_dims(0, 1).swap_dims(0, 1),
                )
            };
            let later = a.greater(o).int();
            (later.clone().sum_dim(1), later)
        };
        let ((got_sums, got), jobs) = gathers(|| {
            let (s, m) = run(true);
            (int_values(s), int_values(m))
        });
        let ((copy_sums, copy), copy_jobs) = gathers(|| {
            let (s, m) = run(false);
            (int_values(s), int_values(m))
        });
        assert_eq!(got, copy, "the mask, against the copy");
        assert_eq!(got_sums, copy_sums, "its row counts, against the copy");
        assert!(
            jobs < copy_jobs,
            "the views ran {jobs} gather jobs, the copies {copy_jobs}"
        );
        let later = flex_int(&attended, [1, len])
            .add_scalar(1)
            .expand([c, len])
            .greater(flex_int(&own, [c, 1]).add_scalar(1).expand([c, len]))
            .int();
        assert_eq!(
            got_sums,
            int_values(later.clone().sum_dim(1)),
            "row counts against burn-flex"
        );
        assert_eq!(got, int_values(later), "the mask against burn-flex");
    })
}
