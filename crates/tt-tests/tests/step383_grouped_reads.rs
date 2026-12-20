//! The ways a grouped product's units may read their pages (`docs/plans/operand-reuse.md` R1b;
//! `tensor::GroupedReads`, `Session::matmul_grouped_reading`) are one product: a page's jobs
//! started at a job of its own, a job's `B` read into a second set of slots while the job before it
//! computes, and a page's id read once.
//!
//! The claims, over both forms (`gate`/`up`'s columns, with a narrower last block, and `down`'s
//! rows), several jobs a page and several pages a unit:
//! - **today's bits**, fresh and replayed, every page read or the unused ones skipped, with 1e30
//!   left beforehand in the slots the way itself uses (`grouped::poison_reading`);
//! - **the same operands' bytes** (the host's count), and of the ids a tile a job, or one a page;
//! - **each is the schedule it names**: every job of an overlapped product runs overlapped, and none
//!   of another's.
//!
//! Negative control: the ids moved by one expert are not the product, in every way. That the waits
//! of the overlapped one cover each slot it reuses, and that a wrong footprint or a missing break
//! between pages is caught, is `tt-kernels`' `the_overlap_waits_for_every_slot_it_reuses`.

use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{Elem, GroupedReads, Routed};
use tt_tests::backend::with_session;
use tt_tests::grouped::{
    bytes_reading, poison_reading, product, product_reading, values, weight, Shape,
};

const EXPERTS: usize = 3;
const ZERO: u32 = EXPERTS as u32;

fn ways() -> Vec<GroupedReads> {
    let mut v = Vec::new();
    for rotated in [false, true] {
        for overlapped in [false, true] {
            for ids_once in [false, true] {
                v.push(GroupedReads {
                    rotated,
                    overlapped,
                    ids_once,
                });
            }
        }
    }
    v
}

fn check(mode: Routed, block: usize, other: usize) {
    let shape = Shape {
        mode,
        experts: EXPERTS,
        block,
        other,
    };
    with_session(TileChoice::Count(2), |s| {
        s.set_batching(true).unwrap();
        // Three pages a unit; the last two are unused, and the last of them is read all the same.
        let pid = [0, 2, 1, 2, ZERO, ZERO];
        let moved = [1, 0, 2, 0, ZERO, ZERO];
        let (pages, used) = (pid.len(), 4);
        let (ac, n) = (shape.a_cols(), shape.out_cols());
        let b = weight(s, &shape.b_values(29), shape.b_dims());
        let at = s
            .upload(&values(31, pages * 32 * ac), pages * 32, ac)
            .unwrap();
        let want = product(s, shape, &at, &b, &pid, None).unwrap();
        let today = GroupedReads::default();
        let page = 32 * n;
        // A skipped page's rows are undefined.
        let defined = |v: &[u32]| [&v[..used * page], &v[(pages - 1) * page..]].concat();
        for reads in ways() {
            for skip in [None, Some(EXPERTS)] {
                let what = format!("{mode:?} {reads:?}, skip {skip:?}");
                poison_reading(s, shape, pages, reads);
                let before = s.pipelined_blocks();
                let got = product_reading(s, shape, &at, &b, &pid, skip, reads).unwrap();
                let overlapped = s.pipelined_blocks() - before;
                assert_eq!(defined(&got), defined(&want), "{what}");
                if skip.is_none() {
                    assert_eq!(got, want, "{what}: every page read");
                }
                match reads.overlapped {
                    true => assert!(overlapped > 2 * pages as u64, "{what}: overlapped"),
                    false => assert_eq!(overlapped, 0, "{what}: nothing overlapped"),
                }
                // Each unit's `[A, B, requests for them, ids' tiles]`.
                let mut count = |reads| -> Vec<[u64; 4]> {
                    bytes_reading(s, shape, &at, &b, &pid, skip, reads)
                        .iter()
                        .map(|u| {
                            let ids = (u.read - u.a - u.b) / 4096;
                            [u.a, u.b, u.reads - ids, ids]
                        })
                        .collect()
                };
                let (now, was) = (count(reads), count(today));
                for (now, was) in now.iter().zip(&was) {
                    assert_eq!(now[..3], was[..3], "{what}: the same reads");
                    match reads.ids_once {
                        true => assert_eq!(now[3], pages as u64 / 2, "{what}: an id a page"),
                        false => assert_eq!(now[3], was[3], "{what}: an id a job"),
                    }
                    assert!(was[3] > pages as u64, "{what}: several jobs a page");
                }
            }
            let got = product_reading(s, shape, &at, &b, &moved, None, reads).unwrap();
            assert_ne!(got, want, "{mode:?} {reads:?}: the ids choose the blocks");

            // Replayed, as a model runs it.
            let ids = s.upload_bits(&pid, pages, 1, Elem::I32).unwrap();
            s.begin_trace().unwrap();
            let c = s
                .matmul_grouped_reading(
                    &at,
                    &b,
                    &ids,
                    block,
                    mode,
                    tt_kernels::matmul::Fidelity::HiFi2,
                    Elem::F32,
                    None,
                    reads,
                )
                .unwrap();
            let trace = s.end_trace().unwrap();
            poison_reading(s, shape, pages, reads);
            s.replay(trace).unwrap();
            let got = s.download(&c).unwrap();
            let got: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, want, "{mode:?} {reads:?}: replayed");
            s.release_trace(trace).unwrap();
            s.free(c).unwrap();
            s.free(ids).unwrap();
        }
    });
}

/// Two columns a job, the last job one.
#[test]
fn each_way_of_reading_columns_is_todays_product() {
    check(Routed::Columns, 15, 2304);
}

#[test]
fn each_way_of_reading_rows_is_todays_product() {
    check(Routed::Rows, 36, 800);
}
