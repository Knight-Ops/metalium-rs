//! A grouped product over pages of several tile rows (`docs/plans/operand-reuse.md` R2;
//! `tensor::GroupedPages::tiles`): an expert's block is read once for up to `32 G` of its tokens,
//! where pages of one tile row read it once each.
//!
//! The claims, for `G` of 2, 4 and 8 and both forms:
//! - **Each row is, bit for bit, its row of the product over pages of one tile row** (the same `A`,
//!   each page's id given to its `G` rows; `step350` holds that form to the plain product): every
//!   output tile's `K` chain is the same, whatever the page.
//! - **`B`'s bytes** (the host's count) fall to a block a page for each row block a page takes.
//! - The skip (`step381`) holds over such pages.
//!
//! Negative control: two pages' experts exchanged is not the product (the block each page reads is
//! its own expert's).

use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{GroupedPages, Layout, Routed};
use tt_tests::backend::with_session;
use tt_tests::grouped::{bfp8_slot, bytes, poison, product, values, weight, Shape};

const EXPERTS: usize = 3;

fn check(mode: Routed, block: usize, other: usize, sizes: &[usize]) {
    let shape = Shape {
        mode,
        experts: EXPERTS,
        block,
        other,
    };
    with_session(TileChoice::Count(8), |s| {
        s.set_batching(true).unwrap();
        let b = weight(s, &shape.b_values(5), shape.b_dims(), Layout::Interleaved);
        let (ac, n) = (shape.a_cols(), shape.out_cols());
        for &g in sizes {
            let zero = EXPERTS as u32;
            let pid = [0, 1, 1, 2, zero, zero, zero];
            let (pages, used) = (pid.len(), 4);
            let rows = pages * 32 * g;
            let at = s.upload(&values(g as u64, rows * ac), rows, ac).unwrap();
            let one = GroupedPages::ONE_TILE_ROW;
            let each: Vec<u32> = pid.iter().flat_map(|&e| vec![e; g]).collect();
            let want = product(s, shape, &at, &b, &each, one).unwrap();
            let group = GroupedPages {
                tiles: g,
                skip: None,
            };
            let got = product(s, shape, &at, &b, &pid, group).unwrap();
            assert_eq!(got, want, "{mode:?}: pages of {g} tile rows");

            let skip = GroupedPages {
                skip: Some(EXPERTS),
                ..group
            };
            poison(s, shape, pages, g);
            let got = product(s, shape, &at, &b, &pid, skip).unwrap();
            let page = 32 * g * n;
            assert_eq!(
                got[..used * page],
                want[..used * page],
                "{mode:?} {g}: used"
            );
            let last = (pages - 1) * page;
            assert_eq!(got[last..], want[last..], "{mode:?} {g}: the last page");

            // Pages 0 and 3 exchange experts.
            let swapped = [2, 1, 1, 0, zero, zero, zero];
            let got = product(s, shape, &at, &b, &swapped, group).unwrap();
            assert_ne!(
                got[..page],
                want[..page],
                "{mode:?} {g}: another expert's block"
            );
            assert_eq!(got[page..3 * page], want[page..3 * page]);

            let b_of =
                |v: Vec<tt_kernels::profile_mode::OpBytes>| -> u64 { v.iter().map(|u| u.b).sum() };
            let before = b_of(bytes(s, shape, &at, &b, &each, one));
            let after = b_of(bytes(s, shape, &at, &b, &pid, group));
            let skipped = b_of(bytes(s, shape, &at, &b, &pid, skip));
            let block = shape.block_tiles() * bfp8_slot();
            assert_eq!(before, (pages * g) as u64 * block, "a block a tile row");
            let a_page = after / pages as u64;
            assert_eq!(after % pages as u64, 0);
            assert_eq!(a_page % block, 0);
            assert!(
                a_page / block <= (g as u64).div_ceil(2),
                "{mode:?} {g}: {} blocks a page",
                a_page / block
            );
            assert_eq!(skipped, (used as u64 + 1) * a_page);
            println!("MEASURE pages of {g} tile rows {mode:?}: B bytes {before} -> {after} -> {skipped} skipping");
            s.free(at).unwrap();
        }
    });
}

#[test]
fn pages_of_several_tile_rows_by_columns() {
    check(Routed::Columns, 4, 256, &[2, 4, 8]);
}

#[test]
fn pages_of_several_tile_rows_by_rows() {
    check(Routed::Rows, 8, 128, &[2, 4, 8]);
}
