//! D4 gate: rows gathered on the card -- an embedding's lookup.
//!
//! `Session::gather_rows` builds each output tile from 64-byte face-row reads
//! (any source row into any output row: every face-row is congruent to
//! `TILE_DATA` mod 64) and writes it out after a `WAIT`. The claim: bit for
//! bit the host's row selection -- repeated rows, rows from two sources,
//! ragged widths, a row count off the tile grid -- and a row that does not
//! exist refused before anything runs. Watched failing with the face halves
//! swapped.

use tt_tests::backend::{with_gate_tile, with_tiles};
use tt_tests::compare::assert_same_bits;
use tt_tests::data::unit_floats;

#[test]
fn gathered_rows_are_the_host_s_selection() {
    with_gate_tile(|s| {
        for (vocab, cols, n) in [(64, 64, 128), (100, 70, 37), (40, 32, 96)] {
            let w = unit_floats(vocab as u64, vocab * cols);
            let z = unit_floats(1, 3 * cols);
            let dw = s.upload(&w, vocab, cols).unwrap();
            let dz = s.upload(&z, 3, cols).unwrap();
            // Rows of `w` in a scrambled order with repeats, every 7th from `z`.
            let rows: Vec<(usize, usize)> = (0..n)
                .map(|i| {
                    if i % 7 == 6 {
                        (1, i % 3)
                    } else {
                        (0, (i * 37 + 11) % vocab)
                    }
                })
                .collect();
            let got = s.gather_rows(&[&dw, &dz], &rows, cols).unwrap();
            assert_eq!([got.rows, got.cols], [n, cols]);
            let want: Vec<f32> = rows
                .iter()
                .flat_map(|&(k, r)| {
                    let src = if k == 0 { &w } else { &z };
                    src[r * cols..(r + 1) * cols].to_vec()
                })
                .collect();
            assert_same_bits(
                &s.download(&got).unwrap(),
                &want,
                &format!("{n} rows of [{vocab}, {cols}]"),
            );
        }
        let w = unit_floats(9, 64 * 32);
        let dw = s.upload(&w, 64, 32).unwrap();
        let e = s.gather_rows(&[&dw], &[(0, 3), (0, 64)], 32).unwrap_err();
        assert!(e.to_string().contains("which has none"), "{e}");
    });
}

/// `Session::rows_add` -- an embedding's gradient: `value`'s rows added to
/// the rows the indices name, each row's additions in index order -- bit for
/// bit the host's sequential `+=`, with rows repeated up to five times,
/// untouched rows kept to the bit, and ragged widths. Watched failing with
/// the rounds' occurrences reversed.
#[test]
fn rows_added_by_index_are_the_host_s_sequential_sums() {
    with_gate_tile(|s| {
        for (vocab, cols, n) in [(64, 64, 128), (100, 70, 37)] {
            let t = unit_floats(vocab as u64 + 1, vocab * cols);
            let v = unit_floats(n as u64 + 2, n * cols);
            // Small indices repeat: row 3 appears every fifth index.
            let idx: Vec<usize> = (0..n)
                .map(|i| if i % 5 == 0 { 3 } else { (i * 13 + 7) % vocab })
                .collect();
            let dt = s.upload(&t, vocab, cols).unwrap();
            let dv = s.upload(&v, n, cols).unwrap();
            let got = s.rows_add(&dt, &idx, &dv).unwrap();
            let mut want = t.clone();
            for (i, &r) in idx.iter().enumerate() {
                for c in 0..cols {
                    want[r * cols + c] += v[i * cols + c];
                }
            }
            assert_same_bits(
                &s.download(&got).unwrap(),
                &want,
                &format!("{n} rows into [{vocab}, {cols}]"),
            );
            // The input is untouched.
            assert_same_bits(&s.download(&dt).unwrap(), &t, "the input");
        }
        let t = unit_floats(5, 64 * 32);
        let dt = s.upload(&t, 64, 32).unwrap();
        let src = s.upload(&t[..32 * 32], 32, 32).unwrap();
        let e = s.write_rows(&dt, &src, &[(1, 0), (1, 2)]).unwrap_err();
        assert!(e.to_string().contains("twice"), "{e}");
    });
}

/// On 16 units, a gather of fewer output tiles than units is dealt by rows (a stacked product's
/// `[heads, n]` output, `tensor::GATHER_DEAL_ROWS` a unit at least): each row one read of its two
/// face rows and two writes into place. Bit for bit the host's selection, over an output first
/// filled with NaN where it is allocated (a gather writes only its rows): one row from each of 32
/// tiles (the stacking), 9 rows and 37 rows (ragged), two sources, repeats, a ragged width, rows
/// on both faces of their tiles; and a gather of more tiles than units, dealt by tiles as before.
/// Watched failing with the read landing at the source row's place, not the output row's.
#[test]
fn rows_dealt_over_units_are_the_host_s_selection() {
    with_tiles(16, |s| {
        for (vocab, cols, n, stacked) in [
            (1024usize, 64usize, 32usize, true),
            (1024, 70, 9, true),
            (100, 70, 37, false),
            (64, 2048, 33, false),
        ] {
            let w = unit_floats(vocab as u64 + cols as u64, vocab * cols);
            let z = unit_floats(2, 3 * cols);
            let dw = s.upload(&w, vocab, cols).unwrap();
            let dz = s.upload(&z, 3, cols).unwrap();
            let rows: Vec<(usize, usize)> = (0..n)
                .map(|i| match (stacked, i % 7) {
                    (true, _) => (0, i * 32 + i % 32),
                    (false, 6) => (1, i % 3),
                    _ => (0, (i * 37 + 11) % vocab),
                })
                .collect();
            // Where the output will be allocated, NaN first: freed, the next allocation of the
            // same size reuses it.
            let nan = s.upload(&vec![f32::NAN; n * cols], n, cols).unwrap();
            s.free(nan).unwrap();
            let got = s.gather_rows(&[&dw, &dz], &rows, cols).unwrap();
            let want: Vec<f32> = rows
                .iter()
                .flat_map(|&(k, r)| {
                    let src = if k == 0 { &w } else { &z };
                    src[r * cols..(r + 1) * cols].to_vec()
                })
                .collect();
            assert_same_bits(
                &s.download(&got).unwrap(),
                &want,
                &format!("{n} rows of [{vocab}, {cols}] on 16 units"),
            );
            for t in [got, dw, dz] {
                s.free(t).unwrap();
            }
        }
    });
}
