//! A grouped product's pages that hold no tokens read nothing (`docs/plans/operand-reuse.md` R1;
//! `tensor::GroupedPages::skip`, `record::GATHER_INDEXED`'s skip word): the mover drops both
//! operands of a page whose id is the zero block, and only the table's last page, whose last row is
//! the slot of every pick not on the card, is still read.
//!
//! The claims, over both forms (`gate`/`up`'s columns, `down`'s rows):
//! - **The used pages and the last page are the product's that reads every page, bit for bit**, with
//!   1e30 left beforehand in every unit's L1 slots and `Dst` and in the GDDR the result takes, and in
//!   the skipped pages' own rows of `A` (`grouped::poison`). What `step384` adds: nothing downstream reads the rest.
//! - **Nothing of a skipped page is looked at**, its id included: an id past the weight's blocks,
//!   which the mover refuses where it would read, passes.
//! - **`B`'s bytes** (the host's count, each gather resolved by its page's id) are a block for each
//!   used page and one for the last, from a block for every page.
//!
//! Negative control: a used page wrongly skipped (the skip one expert early) is not its product.

use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{GroupedPages, Layout, Routed};
use tt_tests::backend::with_session;
use tt_tests::grouped::{bfp8_slot, bytes, poison, product, values, weight, Shape, POISON};

const EXPERTS: usize = 4;
const ZERO: u32 = EXPERTS as u32;

fn check(mode: Routed, block: usize, other: usize) {
    let shape = Shape {
        mode,
        experts: EXPERTS,
        block,
        other,
    };
    with_session(TileChoice::Count(8), |s| {
        s.set_batching(true).unwrap();
        // A route table's ids: used pages in ascending expert, then unused. 13 pages on 8 units, so
        // a unit runs a skipped page after a used one, and the last page after a used one.
        let pid: Vec<u32> = [0, 0, 1, 2, 2, 3].into_iter().chain([ZERO; 7]).collect();
        let (pages, used) = (pid.len(), 6);
        let (ac, n) = (shape.a_cols(), shape.out_cols());
        let mut a = values(11, pages * 32 * ac);
        let b = weight(s, &shape.b_values(23), shape.b_dims(), Layout::Interleaved);
        let at = s.upload(&a, pages * 32, ac).unwrap();
        let all = GroupedPages::ONE_TILE_ROW;
        let skip = GroupedPages {
            skip: Some(EXPERTS),
            ..all
        };
        let want = product(s, shape, &at, &b, &pid, all).unwrap();
        // The skipped pages' tokens, poisoned.
        a[used * 32 * ac..(pages - 1) * 32 * ac].fill(POISON);
        let poisoned = s.upload(&a, pages * 32, ac).unwrap();
        let page = 32 * n;
        let defined = |v: &[u32]| [&v[..used * page], &v[(pages - 1) * page..]].concat();

        poison(s, shape, pages, 1);
        let got = product(s, shape, &poisoned, &b, &pid, skip).unwrap();
        assert_eq!(
            defined(&got),
            defined(&want),
            "{mode:?}: used and last pages"
        );
        assert!(
            got[(pages - 1) * page..].iter().all(|&x| x << 1 == 0),
            "{mode:?}: the last page is zero"
        );
        // The poison reached the skipped pages, so a reader of them would have shown.
        assert_ne!(got, want, "{mode:?}: skipped pages are undefined");

        // Ids past the blocks in skipped pages: never looked up.
        let mut past = pid.clone();
        past[used..pages - 1].fill(ZERO + 9);
        let got = product(s, shape, &poisoned, &b, &past, skip).unwrap();
        assert_eq!(
            defined(&got),
            defined(&want),
            "{mode:?}: ids past the blocks"
        );

        // The host's count.
        let sum = |v: Vec<tt_kernels::profile_mode::OpBytes>| {
            v.iter().fold([0; 2], |t, u| [t[0] + u.a, t[1] + u.b])
        };
        let before = sum(bytes(s, shape, &at, &b, &pid, all));
        let after = sum(bytes(s, shape, &at, &b, &pid, skip));
        let block = shape.block_tiles() * bfp8_slot();
        let row = (ac / 32) as u64 * 4096;
        assert!(before[0] >= pages as u64 * row);
        assert_eq!(before[1], pages as u64 * block, "{mode:?}: B before");
        assert_eq!(after[1], (used + 1) as u64 * block, "{mode:?}: B after");
        assert_eq!(after[0] * pages as u64, before[0] * (used + 1) as u64);
        println!("MEASURE skipped pages {mode:?}: [A, B] bytes {before:?} -> {after:?}");

        // Negative control: expert 3's page taken as unused.
        poison(s, shape, pages, 1);
        let early = GroupedPages {
            skip: Some(EXPERTS - 1),
            ..all
        };
        let got = product(s, shape, &poisoned, &b, &pid, early).unwrap();
        assert_eq!(
            got[..5 * page],
            want[..5 * page],
            "{mode:?}: the pages before"
        );
        assert_ne!(
            got[5 * page..6 * page],
            want[5 * page..6 * page],
            "{mode:?}: a used page skipped is caught"
        );
        // And it is the skip that spares the ids: read, one past the blocks stops the mover. Last,
        // as a refusal leaves the session's units stopped.
        let refused = product(s, shape, &poisoned, &b, &past, all);
        assert!(refused.is_err(), "{mode:?}: read, an id past the blocks");
    });
}

#[test]
fn skipped_pages_of_columns_read_nothing() {
    check(Routed::Columns, 4, 96);
}

#[test]
fn skipped_pages_of_rows_read_nothing() {
    check(Routed::Rows, 4, 96);
}

/// Several blocks a page, `A` held across them (`record::GATHER_A_RESIDENT`).
#[test]
fn skipped_pages_of_several_blocks_read_nothing() {
    check(Routed::Columns, 16, 768);
}
