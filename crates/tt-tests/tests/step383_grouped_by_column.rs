//! A grouped product over a weight laid by column (`docs/plans/operand-reuse.md` R2;
//! `tensor::Layout::ByColumn`, `record::REF_L1_BY_COLUMN`): a page reads each column of its
//! expert's block in large pieces, where an interleaved weight is read a tile a request.
//!
//! The claims, for pages of one and of two tile rows and both forms:
//! - the bits are the interleaved weight's;
//! - the host's count: the same bytes of `B`, in fewer reads.
//!
//! Negative control: the ids moved by one expert over the weight laid by column is not the product.

use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{GroupedPages, Layout, Routed};
use tt_tests::backend::with_session;
use tt_tests::grouped::{bytes, product, values, weight, Shape};

/// `B`'s columns a multiple of the 8 channels, so a weight is laid by column
/// (`Layout::for_weight`).
fn check(mode: Routed, block: usize, other: usize) {
    let shape = Shape {
        mode,
        experts: 3,
        block,
        other,
    };
    with_session(TileChoice::Count(8), |s| {
        s.set_batching(true).unwrap();
        let v = shape.b_values(7);
        let tiled = weight(s, &v, shape.b_dims(), Layout::Interleaved);
        let columns = weight(s, &v, shape.b_dims(), Layout::ByColumn);
        let pid = [0, 2, 1, 1, 2, 3];
        for tiles in [1, 2] {
            let pages = GroupedPages { tiles, skip: None };
            let rows = pid.len() * 32 * tiles;
            let ac = shape.a_cols();
            let at = s.upload(&values(9, rows * ac), rows, ac).unwrap();
            let want = product(s, shape, &at, &tiled, &pid, pages).unwrap();
            let got = product(s, shape, &at, &columns, &pid, pages).unwrap();
            assert_eq!(got, want, "{mode:?}, {tiles} tile rows a page");
            let moved = [1, 0, 2, 2, 0, 3];
            let got = product(s, shape, &at, &columns, &moved, pages).unwrap();
            assert_ne!(got, want, "{mode:?}: the ids choose the columns");
            let mut sum = |b| {
                bytes(s, shape, &at, b, &pid, pages)
                    .iter()
                    .fold([0; 2], |t, u| [t[0] + u.b, t[1] + u.reads])
            };
            let ([b0, r0], [b1, r1]) = (sum(&tiled), sum(&columns));
            assert_eq!(b0, b1, "{mode:?}: the same bytes");
            assert!(r1 < r0, "{mode:?}: {r0} reads, by column {r1}");
            println!(
                "MEASURE by column {mode:?}, {tiles} tile rows: B {b0} bytes, {r0} -> {r1} reads"
            );
            s.free(at).unwrap();
        }
    });
}

#[test]
fn a_weight_laid_by_column_under_columns() {
    check(Routed::Columns, 8, 512);
}

#[test]
fn a_weight_laid_by_column_under_rows() {
    check(Routed::Rows, 8, 512);
}
