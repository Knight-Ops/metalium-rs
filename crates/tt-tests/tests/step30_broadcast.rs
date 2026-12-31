//! Phase 10 gate (R2's groundwork): binary ops with a broadcast operand.
//!
//! `a (op) b` with `b` one row (`[1, cols]`, laid into `Dst` by sub-run
//! unpacks) or one column (`[rows, 1]`, made into a whole tile by the mover's
//! `READ_BROADCAST_COL`), for `ADD`, `SUB`, `MUL` -- `burn-flex` bit for bit --
//! and `DIV`, within the one ulp `step28_division` derives. The device is held
//! bit for bit to the program (`ops::reference`), and each output's padding
//! claim to its raw tiles: a broadcast lands in the padding along the
//! dimension it is broadcast in.

use tt_kernels::kind;
use tt_kernels::sfpu::ops::{kind_sfpu, reference};
use tt_kernels::tensor::Eltwise;
use tt_kernels::tensor::Pad;
use tt_tests::backend::with_gate_tile;
use tt_tests::compare::{flex, values_of};
use tt_tests::data::divisible_floats;

#[test]
fn row_and_column_broadcasts_match_flex() {
    with_gate_tile(|s| {
        for [r, c] in [[37, 70], [64, 96]] {
            let av = divisible_floats(r as u64, r * c);
            let (rowv, colv) = (divisible_floats(7, c), divisible_floats(9, r));
            let a = s.upload(&av, r, c).unwrap();
            let row = s.upload(&rowv, 1, c).unwrap();
            let col = s.upload(&colv, r, 1).unwrap();
            let fa = flex(&av, r, c);
            let (frow, fcol) = (flex(&rowv, 1, c), flex(&colv, r, 1));
            let cases = [
                (
                    "add row",
                    kind::ADD,
                    &row,
                    &rowv,
                    values_of(fa.clone() + frow.clone()),
                ),
                (
                    "sub row",
                    kind::SUB,
                    &row,
                    &rowv,
                    values_of(fa.clone() - frow.clone()),
                ),
                (
                    "mul row",
                    kind::MUL,
                    &row,
                    &rowv,
                    values_of(fa.clone() * frow.clone()),
                ),
                (
                    "div row",
                    kind_sfpu::DIV,
                    &row,
                    &rowv,
                    values_of(fa.clone() / frow),
                ),
                (
                    "add col",
                    kind::ADD,
                    &col,
                    &colv,
                    values_of(fa.clone() + fcol.clone()),
                ),
                (
                    "sub col",
                    kind::SUB,
                    &col,
                    &colv,
                    values_of(fa.clone() - fcol.clone()),
                ),
                (
                    "mul col",
                    kind::MUL,
                    &col,
                    &colv,
                    values_of(fa.clone() * fcol.clone()),
                ),
                ("div col", kind_sfpu::DIV, &col, &colv, values_of(fa / fcol)),
            ];
            for (name, k, b, bv, want) in cases {
                let out = s
                    .eltwise(
                        Eltwise {
                            scalar2: 0.0,
                            kind: k,
                            scalar: 0.0,
                        },
                        &a,
                        Some(b),
                    )
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let got = s.download(&out).unwrap();
                let model = reference(k, 0.0, &av, Some(bv), r, c);
                for (i, (g, m)) in got.iter().zip(&model).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        m.to_bits(),
                        "[{r}, {c}] {name}: element {i}: device {g:e}, program {m:e}"
                    );
                }
                for (i, (m, w)) in model.iter().zip(&want).enumerate() {
                    if w.is_nan() {
                        assert!(m.is_nan(), "[{r}, {c}] {name}: element {i}");
                    } else if k == kind_sfpu::DIV
                        && w.is_finite()
                        && *w != 0.0
                        && w.abs() >= f32::MIN_POSITIVE
                    {
                        let d = (i64::from(m.to_bits()) - i64::from(w.to_bits())).unsigned_abs();
                        assert!(d <= 1, "[{r}, {c}] {name}: element {i}: {m:e} vs {w:e}");
                    } else if k == kind_sfpu::DIV && w.abs() < f32::MIN_POSITIVE {
                        assert_eq!(
                            m.abs(),
                            0.0,
                            "[{r}, {c}] {name}: element {i}: a flushed denormal"
                        );
                    } else {
                        assert_eq!(
                            m.to_bits(),
                            w.to_bits(),
                            "[{r}, {c}] {name}: element {i}: {m:e} vs {w:e}"
                        );
                    }
                }
                // What the output's padding claims, it holds.
                if out.pad() == Pad::Zero {
                    let [rt, ct] = out.grid();
                    let raw = s.download_padded(&out).unwrap();
                    for rr in 0..32 * rt {
                        for cc in 0..32 * ct {
                            if rr >= r || cc >= c {
                                assert!(
                                    raw[rr * 32 * ct + cc] == 0.0,
                                    "{name}: padding ({rr}, {cc})"
                                );
                            }
                        }
                    }
                }
                s.free(out).unwrap();
            }
            for t in [a, row, col] {
                s.free(t).unwrap();
            }
        }
    });
}
