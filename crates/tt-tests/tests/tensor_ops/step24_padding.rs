//! Phase 10 gate (F0): a ragged tensor's padding is a property of the tensor.
//!
//! The hardware computes whole tiles, so what a ragged tensor's edge tiles hold
//! past its last row or column reaches anything that accumulates over them.
//! Each op says what it needs of its inputs' padding and what it leaves
//! (`tt_kernels::tensor::OpPadding`), and the session refills edge tiles when
//! the two differ. The claims, against `burn-flex` bit for bit:
//!
//! - every producer that dirties padding (`ADD_ROW` writes the bias into the
//!   padding rows, `MUL_SCALAR` by infinity turns zero padding into NaN) chained
//!   into every consumer that accumulates over it (the column sum, a matmul
//!   whose `K` is ragged, either operand, either orientation) gives Flex's
//!   result;
//! - what each output's `pad()` claims is what its raw tiles hold;
//! - a view, which shares its parent's slots, is filled through a copy: the
//!   parent's padding is left as it was;
//! - a tensor ragged in its rows alone is refilled from a row of zeros, its live rows untouched, for
//!   any count of them; from a row of ones the products are wrong (the control);
//! - a trace that writes its state in place from a tensor with garbage in its padding leaves none for
//!   a product to accumulate, neither its own at the next replay nor an eager one between two.
//!
//! The values are small integers, so every sum and product is exact in FP32
//! (and in TF32 for the matmul's operands), and the summation order cannot
//! matter: Flex is the answer, not an approximation of it.

use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::Session;
use tt_kernels::tensor::Operand;
use tt_kernels::tensor::{DramTensor, Elem, Eltwise, Pad};
use tt_tests::backend::{with_gate_tile, Sess};
use tt_tests::compare::{flex, values_of};
use tt_tests::ops::leave_nan;
use tt_tests::padding::{datums, is_honest};

fn ints(seed: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7 + seed) % 9) as f32 - 4.0).collect()
}

/// NaNs compare by class: the hardware's NaN payload is its own.
fn assert_same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}: element {i}: {g} vs NaN");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}: element {i}: {g} vs {w}");
        }
    }
}

fn with_session(f: impl FnOnce(&mut Sess<'_>)) {
    with_gate_tile(|s| {
        // The refill rules of whole-tile reads: a thin read of a ragged `A` leaves its output's
        // padding undefined by design, and `step190` gates what follows one.
        s.set_thin_matmul_reads(false);
        f(s);
    });
}

fn mm<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    ta: bool,
    b: &DramTensor,
    tb: bool,
) -> DramTensor {
    s.matmul_dram(
        Operand::new(a, ta),
        Operand::new(b, tb),
        (SrcRoute::Tf32FromFp32, Fidelity::HiFi4),
        tt_tests::harness::BUDGET,
    )
    .unwrap()
}

/// Every dirtying producer into every accumulating consumer.
#[test]
fn dirty_padding_never_reaches_an_accumulation() {
    with_session(|s| {
        for (r, c) in [(37, 70), (50, 40)] {
            let xv = ints(1, r * c);
            let bv = ints(2, c);
            let yv = ints(3, r * 24);
            let wv = ints(4, c * 24);
            let x = s.upload(&xv, r, c).unwrap();
            let b = s.upload(&bv, 1, c).unwrap();
            let y = s.upload(&yv, r, 24).unwrap();
            let w = s.upload(&wv, c, 24).unwrap();
            let dv = ints(8, 24);
            let d = s.upload(&dv, 1, 24).unwrap();
            let (fx, fb) = (flex(&xv, r, c), flex(&bv, 1, c));
            let (fy, fw) = (flex(&yv, r, 24), flex(&wv, c, 24));
            for x in [&x, &b, &y, &w, &d] {
                assert_eq!(x.pad(), Pad::Zero, "upload pads with zeros");
            }

            let add_row = Eltwise {
                scalar2: 0.0,
                kind: kind::ADD_ROW,
                scalar: 0.0,
            };
            let inf = Eltwise {
                scalar2: 0.0,
                kind: kind::MUL_SCALAR,
                scalar: f32::INFINITY,
            };
            let relu = Eltwise {
                scalar2: 0.0,
                kind: kind::RELU,
                scalar: 0.0,
            };
            let xb = s.eltwise(add_row, &x, Some(&b)).unwrap();
            let fxb = fx.clone() + fb;
            let xi = s.eltwise(inf, &x, None).unwrap();
            let fxi = fx * f32::INFINITY;
            let rxb = s.eltwise(relu, &xb, None).unwrap();
            let frxb = burn::tensor::activation::relu(fxb.clone());
            // Dirty on the other side of `K` too: a zero there would hide
            // dirt on this side (`bias * 0`), and a gate must not.
            let yd = s.eltwise(add_row, &y, Some(&d)).unwrap();
            let fyd = fy.clone() + flex(&dv, 1, 24);
            for (t, what) in [(&xb, "x + b"), (&xi, "x * inf"), (&rxb, "relu(x + b)")] {
                assert_eq!(t.pad(), Pad::Undefined, "{what} [{r}, {c}]: dirty padding");
                is_honest(s, t, what);
            }

            // The column sum, over each producer: it reads only valid rows.
            for (t, ft, what) in [
                (&xb, &fxb, "x + b"),
                (&xi, &fxi, "x * inf"),
                (&rxb, &frxb, "relu(x + b)"),
            ] {
                let sum = s.sum_rows(t).unwrap();
                assert_same(
                    &s.download(&sum).unwrap(),
                    &values_of(ft.clone().sum_dim(0)),
                    &format!("[{r}, {c}]: ({what}).sum_dim(0)"),
                );
                is_honest(s, &sum, "the sum");
                s.free(sum).unwrap();
            }

            // A ragged K, in each operand and orientation: the matmul refills
            // its operands' padding first.
            let cases = [
                // `K` = r, the rows: a weight gradient's shape.
                (
                    &xb,
                    true,
                    &yd,
                    false,
                    fxb.clone().transpose().matmul(fyd.clone()),
                    "(x + b)^T @ (y + d)",
                ),
                (
                    &yd,
                    true,
                    &rxb,
                    false,
                    fyd.transpose().matmul(frxb.clone()),
                    "(y + d)^T @ relu(x + b)",
                ),
                (
                    &xb,
                    true,
                    &y,
                    false,
                    fxb.clone().transpose().matmul(fy),
                    "(x + b)^T @ y",
                ),
                // `K` = c, the columns: a forward layer's shape.
                (
                    &xb,
                    false,
                    &w,
                    false,
                    fxb.clone().matmul(fw.clone()),
                    "(x + b) @ w",
                ),
                (
                    &rxb,
                    false,
                    &w,
                    false,
                    frxb.clone().matmul(fw),
                    "relu(x + b) @ w",
                ),
            ];
            for (a, ta, bb, tb, want, what) in cases {
                let p = mm(s, a, ta, bb, tb);
                assert_same(
                    &s.download(&p).unwrap(),
                    &values_of(want),
                    &format!("[{r}, {c}]: {what}"),
                );
                assert_eq!(p.pad(), Pad::Zero);
                is_honest(s, &p, what);
                s.free(p).unwrap();
            }
            // The fills were in place, on tensors that own their slots.
            assert_eq!(xb.pad(), Pad::Zero, "refilled by the first matmul over it");
            is_honest(s, &xb, "x + b after a matmul");
            is_honest(s, &rxb, "relu(x + b) after a matmul");
            for t in [x, b, y, w, d, xb, xi, rxb, yd] {
                s.free(t).unwrap();
            }
        }
    });
}

/// A view shares its parent's slots, so it is refilled through a copy, and
/// the parent's padding -- which other views may rely on -- is left alone.
#[test]
fn a_view_is_filled_through_a_copy() {
    with_session(|s| {
        let (r, c) = (50, 40);
        let (xv, bv, yv, dv) = (ints(5, r * c), ints(6, c), ints(7, 18 * 24), ints(8, 24));
        let x = s.upload(&xv, r, c).unwrap();
        let b = s.upload(&bv, 1, c).unwrap();
        let y0 = s.upload(&yv, 18, 24).unwrap();
        let d = s.upload(&dv, 1, 24).unwrap();
        let add_row = Eltwise {
            scalar2: 0.0,
            kind: kind::ADD_ROW,
            scalar: 0.0,
        };
        let xb = s.eltwise(add_row, &x, Some(&b)).unwrap();
        // Dirty padding rows on the other side of `K` as well.
        let y = s.eltwise(add_row, &y0, Some(&d)).unwrap();
        let before = datums(s, &xb);
        assert!(
            before.iter().any(|&(_, _, v)| v != 0.0),
            "the bias is in the padding rows"
        );
        // Rows 32..50: the last tile row, ragged, ending where the parent does.
        let v = xb.rows_view(32, 18).unwrap();
        assert_eq!(v.pad(), Pad::Undefined);
        let p = mm(s, &v, true, &y, false);
        let fxb = flex(&xv, r, c) + flex(&bv, 1, c);
        let fy = flex(&yv, 18, 24) + flex(&dv, 1, 24);
        let want = fxb.slice([32..50, 0..40]).transpose().matmul(fy);
        assert_same(
            &s.download(&p).unwrap(),
            &values_of(want),
            "view^T @ (y + d)",
        );
        assert_eq!(xb.pad(), Pad::Undefined, "the parent's claim is unchanged");
        assert_eq!(datums(s, &xb), before, "and so are its tiles");
        for t in [x, b, y0, d, y, p, xb] {
            s.free(t).unwrap();
        }
    });
}

/// A tensor ragged in its rows alone, its padding garbage, met by the consumers that need it zero:
/// a product with its rows as `K`, and the sum down them after, are Flex's, its own live rows and
/// those of a view's parent keep their bits, and its padding is zero after. Every live count that
/// ends in another face or on a face's edge. Control: repaired from ones, the products differ.
#[test]
fn padding_rows_are_refilled_from_a_row_of_zeros() {
    use tt_kernels::session::probe_repair_with_ones;
    // A product of one row adds the padding's zeros to its own, and Flex's does not.
    let unsigned = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x + 0.0).collect() };
    with_session(|s| {
        let c = 96;
        for (r, ones) in [1, 4, 15, 16, 17, 31, 36, 52]
            .map(|r| (r, false))
            .into_iter()
            .chain([(4, true), (20, true)])
        {
            let what = format!("[{r}, {c}]{}", if ones { " from ones" } else { "" });
            let (xv, bv, yv) = (ints(r, r * c), ints(6, c), ints(7, r * 64));
            let x = s.upload(&xv, r, c).unwrap();
            let b = s.upload(&bv, 1, c).unwrap();
            let y0 = s.upload(&yv, r, 64).unwrap();
            let d = s.upload(&ints(8, 64), 1, 64).unwrap();
            let add_row = Eltwise {
                scalar2: 0.0,
                kind: kind::ADD_ROW,
                scalar: 0.0,
            };
            let dirty = |s: &mut Session<_>, x: &DramTensor, b: &DramTensor| {
                leave_nan(s, c);
                let xb = s.eltwise(add_row, x, Some(b)).unwrap();
                assert_eq!(xb.pad(), Pad::Undefined, "{what}");
                let garbage = datums(s, &xb).iter().any(|&(_, _, v)| v != 0.0);
                assert!(garbage, "{what}: the padding holds something");
                xb
            };
            let fxb = flex(&xv, r, c) + flex(&bv, 1, c);
            let live = values_of(fxb.clone());
            probe_repair_with_ones(ones);
            // In place: the tensor owns its slots.
            let (xb, y) = (dirty(s, &x, &b), dirty(s, &y0, &d));
            let p0 = mm(s, &xb, true, &y, false);
            let whole = unsigned(s.download(&p0).unwrap());
            let sum = s.sum_rows(&xb).unwrap();
            let sums = s.download(&sum).unwrap();
            assert_same(
                &s.download(&xb).unwrap(),
                &live,
                &format!("{what}: live rows"),
            );
            // The same product of the last tile row of a parent read through a view.
            let (parent, other) = (dirty(s, &x, &b), dirty(s, &y0, &d));
            let before = (s.download_bits(&parent).unwrap(), datums(s, &parent));
            let first = (r - 1) / 32 * 32;
            let view = parent.rows_view(first, r - first).unwrap();
            let yt = other.rows_view(first, r - first).unwrap();
            let p = mm(s, &view, true, &yt, false);
            let product = unsigned(s.download(&p).unwrap());
            probe_repair_with_ones(false);
            assert!(
                before.0 == s.download_bits(&parent).unwrap(),
                "{what}: the parent"
            );
            if r > 32 {
                // A view of part of it is repaired in a copy.
                let after = datums(s, &parent);
                assert!(before
                    .1
                    .iter()
                    .zip(&after)
                    .all(|(a, b)| a.2.to_bits() == b.2.to_bits()));
            }
            let fy = flex(&yv, r, 64) + flex(&ints(8, 64), 1, 64);
            let want_whole = unsigned(values_of(fxb.clone().transpose().matmul(fy.clone())));
            let want_sum = values_of(fxb.clone().sum_dim(0));
            let (fxb, fy) = (fxb.slice([first..r, 0..c]), fy.slice([first..r, 0..64]));
            let want = unsigned(values_of(fxb.transpose().matmul(fy)));
            if ones {
                assert_ne!(whole, want_whole, "{what}: the product");
                assert_ne!(product, want, "{what}: the view's product");
            } else {
                assert_same(&whole, &want_whole, &format!("{what}: the product"));
                assert_same(&sums, &want_sum, &format!("{what}: the sums"));
                assert_same(&product, &want, &format!("{what}: the view's product"));
                is_honest(s, &xb, &what);
                assert_eq!(xb.pad(), Pad::Zero, "{what}: repaired");
            }
            for t in [x, b, y0, d, y, sum, xb, p0, p, parent, other] {
                s.free(t).unwrap();
            }
        }
    });
}

/// Padding off `K` reaches only the output's padding: an output row reads its row of `op(A)`
/// alone, an output column its column of `op(B)`. So an operand whose `K` is whole tiles is used
/// as it is, however dirty its other padding (`tensor::matmul_padding_off_k`): no refill is
/// queued, the real result is Flex's, and the output's padding is declared undefined -- which a
/// consumer that needs it zero (a matmul over it as `K`) then refills. Dirt along `K` is still
/// refilled (`dirty_padding_never_reaches_an_accumulation`).
#[test]
fn padding_off_k_is_used_as_it_is() {
    with_session(|s| {
        // `M` = 37 and `N` = 24 ragged, `K` = 64 whole tiles. Values in -1..=1, so a product's
        // entries (at most 256 in magnitude) are exact TF32 operands for the matmul after it.
        let (m, k, n) = (37, 64, 24);
        let small = |seed: usize, n: usize| -> Vec<f32> {
            (0..n).map(|i| ((i * 7 + seed) % 3) as f32 - 1.0).collect()
        };
        let (xv, bv, wv, vv, ev) = (
            small(1, m * k),
            small(2, k),
            small(3, k * n),
            small(4, n * k),
            small(5, k),
        );
        let x = s.upload(&xv, m, k).unwrap();
        let b = s.upload(&bv, 1, k).unwrap();
        let w = s.upload(&wv, k, n).unwrap();
        let v = s.upload(&vv, n, k).unwrap();
        let e = s.upload(&ev, 1, k).unwrap();
        let yv = small(6, m * n);
        let y = s.upload(&yv, m, n).unwrap();
        let fy = flex(&yv, m, n);
        let add_row = Eltwise {
            scalar2: 0.0,
            kind: kind::ADD_ROW,
            scalar: 0.0,
        };
        // The bias lands in the padding rows: `x + b` is dirty past `M`, and `v + e`, used
        // transposed as `B`, past `N`.
        let xb = s.eltwise(add_row, &x, Some(&b)).unwrap();
        let ve = s.eltwise(add_row, &v, Some(&e)).unwrap();
        for (t, what) in [(&xb, "x + b"), (&ve, "v + e")] {
            assert_eq!(t.pad(), Pad::Undefined, "{what}: dirty padding");
            assert!(
                datums(s, t).iter().any(|&(_, _, p)| p != 0.0),
                "{what}: the bias is in the padding rows"
            );
        }
        let (fx, fb, fw) = (flex(&xv, m, k), flex(&bv, 1, k), flex(&wv, k, n));
        let fxb = fx.clone() + fb;
        let fve = flex(&vv, n, k) + flex(&ev, 1, k);
        // Ops a product queues: a clean pair's is the matmul's own.
        let queued = |s: &mut Session<_>, a: &DramTensor, ta, bb: &DramTensor, tb| {
            let before = s.host_times().ops;
            let p = mm(s, a, ta, bb, tb);
            (p, s.host_times().ops - before)
        };
        let (clean, alone) = queued(s, &x, false, &w, false);
        assert_same(
            &s.download(&clean).unwrap(),
            &values_of(fx.clone().matmul(fw.clone())),
            "x @ w",
        );
        assert_eq!(clean.pad(), Pad::Zero, "clean operands, clean output");
        s.free(clean).unwrap();
        let cases = [
            (&xb, &w, false, fxb.clone().matmul(fw), "(x + b) @ w"),
            (
                &x,
                &ve,
                true,
                fx.matmul(fve.clone().transpose()),
                "x @ (v + e)^T",
            ),
            (
                &xb,
                &ve,
                true,
                fxb.matmul(fve.transpose()),
                "(x + b) @ (v + e)^T",
            ),
        ];
        for (a, bb, tb, want, what) in cases {
            let (p, ops) = queued(s, a, false, bb, tb);
            assert_eq!(ops, alone, "{what}: no refill queued");
            assert_same(&s.download(&p).unwrap(), &values_of(want.clone()), what);
            assert_eq!(
                p.pad(),
                Pad::Undefined,
                "{what}: the operand's padding is the output's"
            );
            // A consumer that accumulates over the output's padding rows (`K` = `M`, ragged)
            // refills them.
            let pt = mm(s, &p, true, &y, false);
            assert_same(
                &s.download(&pt).unwrap(),
                &values_of(want.transpose().matmul(fy.clone())),
                &format!("({what})^T @ y"),
            );
            is_honest(s, &pt, what);
            for t in [p, pt] {
                s.free(t).unwrap();
            }
        }
        // Used as they were: neither operand was refilled.
        assert_eq!(xb.pad(), Pad::Undefined);
        assert_eq!(ve.pad(), Pad::Undefined);
        for t in [x, b, w, v, e, y, xb, ve] {
            s.free(t).unwrap();
        }
    });
}

/// A state's product with itself, over a ragged `K` on both sides, while a trace writes the state in
/// place from a tensor with garbage there: by a copy, by runs of rows and by a scatter of rows. The
/// product is in the trace, before the write, or eager, after each replay. Each product is Flex's of
/// the state as the replays before left it: the traced one took the padding to be zero at its capture,
/// and what the eager one repairs, the next replay dirties again.
#[test]
fn padding_written_in_place_by_a_replay_reaches_no_product() {
    const REPLAYS: usize = 3;
    let [rows, cols] = [40, 8];
    let add = Eltwise {
        scalar2: 0.0,
        kind: kind::ADD_SCALAR,
        scalar: 1.0,
    };
    with_session(|s| {
        for (way, traced) in ["copy", "row runs", "row scatter"]
            .into_iter()
            .flat_map(|way| [(way, true), (way, false)])
        {
            let mut now = ints(1, rows * cols);
            let state = s.upload(&now, rows, cols).unwrap();
            let at: Vec<u32> = (0..rows as u32).collect();
            let at = s.upload_bits(&at, 1, rows, Elem::I32).unwrap();
            let square = |s: &mut _| mm(s, &state, false, &state, true);

            s.begin_trace().unwrap();
            let product = traced.then(|| square(s));
            let next = s.eltwise(add, &state, None).unwrap();
            assert_eq!(next.pad(), Pad::Undefined, "{way}: the control");
            match way {
                "copy" => s.copy_into(&next, &state).unwrap(),
                "row runs" => s.write_row_runs(&state, &next, &[(0, 0, rows)]).unwrap(),
                _ => s.scatter_rows_into(&state, &at, &next, false).unwrap(),
            }
            let trace = s.end_trace().unwrap();

            for replay in 0..=REPLAYS {
                if replay > 0 {
                    s.replay(trace).unwrap();
                }
                let what = format!("{way}, traced {traced}, replay {replay}");
                let before = now.clone();
                now.iter_mut().for_each(|v| *v += 1.0);
                assert_same(&s.download(&state).unwrap(), &now, &what);
                let (got, of) = match &product {
                    Some(p) => (s.download(p), &before),
                    None => {
                        let p = square(s);
                        (s.download(&p), &now)
                    }
                };
                let of = flex(of, rows, cols);
                let want = values_of(of.clone().matmul(of.transpose()));
                assert_same(&got.unwrap(), &want, &what);
                is_honest(s, &state, &what);
            }
            let kept = if traced { Pad::Zero } else { Pad::Undefined };
            assert_eq!(state.pad(), kept, "{way}, traced {traced}");
            s.release_trace(trace).unwrap();
        }
    });
}
