//! A one-card grouped product's unused pages read no weights (`route::Unused::Skipped`;
//! `docs/guide/mixture-of-experts.md` without a zero block): its route table names them `E`, past the
//! weight's `E` blocks, and the product skips from `E` (`record::GATHER_INDEXED`'s skip word), the
//! table's last page included, where before they named the last expert and read its weights.
//!
//! The claims, over both forms (`gate`/`up`'s columns, `down`'s rows) and several blocks a page:
//! - **The used pages are today's product, bit for bit** (unused pages naming the last expert, every
//!   page read), with 1e30 left beforehand in every unit's slots, `Dst` and the result's GDDR, and in
//!   the unused pages' own rows of `A` (`grouped::poison`).
//! - **`B`'s bytes** (the host's count, each gather resolved by its page's id) are a block for each
//!   used page, from a block for every page; `A`'s fall alike.
//! - **The skip is what spares the id**: read, an id past the blocks stops the mover.
//!
//! Negative control: a used page wrongly marked unused (expert 3's, named `E`) is not today's
//! product.

use tt_kernels::session::TileChoice;
use tt_kernels::tensor::Routed;
use tt_tests::backend::with_session;
use tt_tests::data::unit_floats;
use tt_tests::grouped::{bfp8_slot, bytes, poison, product, weight, Shape, POISON};

const EXPERTS: usize = 4;
/// `E`: past the weight's blocks.
const PAST: u32 = EXPERTS as u32;

/// `B` of exactly `EXPERTS` blocks: no zero block (one card).
fn b_dims(shape: Shape) -> [usize; 2] {
    let blocks = EXPERTS * shape.block * 32;
    match shape.mode {
        Routed::Columns => [shape.other, blocks],
        Routed::Rows => [blocks, shape.other],
    }
}

fn check(mode: Routed, block: usize, other: usize) {
    let shape = Shape {
        mode,
        experts: EXPERTS,
        block,
        other,
    };
    with_session(TileChoice::Count(8), |s| {
        s.set_batching(true).unwrap();
        // Used pages in ascending expert, then unused ones: 13 pages on 8 units, so units run an
        // unused page after a used one, and the last page is one of them.
        let used_ids = [0u32, 0, 1, 2, 2, 3];
        let (pages, used) = (13, used_ids.len());
        let with = |unused: u32| -> Vec<u32> {
            used_ids
                .into_iter()
                .chain(std::iter::repeat_n(unused, pages - used))
                .collect()
        };
        // Today's one-card table (unused pages name the last expert) and this one's.
        let (today, past) = (with(EXPERTS as u32 - 1), with(PAST));
        let (ac, n) = (shape.a_cols(), shape.out_cols());
        let dims = b_dims(shape);
        let mut a = unit_floats(11, pages * 32 * ac);
        let b = weight(s, &unit_floats(23, dims[0] * dims[1]), dims);
        let at = s.upload(&a, pages * 32, ac).unwrap();
        let skip = Some(EXPERTS);
        let want = product(s, shape, &at, &b, &today, None).unwrap();
        // The unused pages' tokens, poisoned.
        a[used * 32 * ac..].fill(POISON);
        let poisoned = s.upload(&a, pages * 32, ac).unwrap();
        let page = 32 * n;

        poison(s, shape, pages);
        let got = product(s, shape, &poisoned, &b, &past, skip).unwrap();
        assert_eq!(
            got[..used * page],
            want[..used * page],
            "{mode:?}: used pages"
        );
        // Nothing of an unused page is computed from its inputs: the last page too.
        assert_ne!(
            got[(pages - 1) * page..],
            want[(pages - 1) * page..],
            "{mode:?}: the last page is skipped"
        );

        // The host's count.
        let sum = |v: Vec<tt_kernels::profile_mode::OpBytes>| {
            v.iter().fold([0; 2], |t, u| [t[0] + u.a, t[1] + u.b])
        };
        let before = sum(bytes(s, shape, &at, &b, &today, None));
        let after = sum(bytes(s, shape, &at, &b, &past, skip));
        let block_bytes = shape.block_tiles() * bfp8_slot();
        assert_eq!(before[1], pages as u64 * block_bytes, "{mode:?}: B before");
        assert_eq!(after[1], used as u64 * block_bytes, "{mode:?}: B after");
        assert_eq!(
            after[0] * pages as u64,
            before[0] * used as u64,
            "{mode:?}: A"
        );
        println!("MEASURE one-card skipped pages {mode:?}: [A, B] bytes {before:?} -> {after:?}");

        // Negative control: expert 3's page wrongly marked unused (named `E`, as a route table
        // that lost its picks would).
        poison(s, shape, pages);
        let mut lost = past.clone();
        lost[5] = PAST;
        let got = product(s, shape, &poisoned, &b, &lost, skip).unwrap();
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
        // Read, the id past the blocks stops the mover. Last, as a refusal leaves the session's
        // units stopped.
        let refused = product(s, shape, &poisoned, &b, &past, None);
        assert!(refused.is_err(), "{mode:?}: read, an id past the blocks");
    });
}

#[test]
fn unused_pages_of_columns_read_no_weights() {
    check(Routed::Columns, 4, 96);
}

#[test]
fn unused_pages_of_rows_read_no_weights() {
    check(Routed::Rows, 4, 96);
}

/// Several blocks a page, `A` held across them (`record::GatherFlags::A_RESIDENT`).
#[test]
fn unused_pages_of_several_blocks_read_no_weights() {
    check(Routed::Columns, 16, 768);
}
