//! A grouped product reads a weight laid by column a column's piece a request, and a page's id once
//! (`docs/guide/mixture-of-experts.md`; `tensor::GroupedProduct`). A weight laid any other way is
//! read a tile a request and the id once a job, as before, so the same weight stored both ways
//! compares the two readings.
//!
//! The claims, over both forms (`gate`/`up`'s columns, with a narrower last job too, and `down`'s
//! rows), several jobs a page and several pages a unit, at Qwen4's and Inkling's block widths:
//! - **the interleaved weight's bits**, fresh and replayed, every page read or the unused ones
//!   skipped, with 1e30 left beforehand in the L1 slots and in freed GDDR (`grouped::poison`);
//! - **the exact product**, computed on the host over small integers;
//! - **the same operands' bytes** (the host's count) in under a half of the requests, and an id a
//!   page, where the interleaved weight's is an id a job.
//!
//! Negative controls: the ids moved by one expert are not the product, against both oracles.

use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{DramTensor, Elem, Grouped, Layout, Routed};
use tt_tests::backend::{with_session, Sess};
use tt_tests::data::unit_floats;
use tt_tests::grouped::{bytes, poison, product, Shape};

const EXPERTS: usize = 3;
const ZERO: u32 = EXPERTS as u32;

fn laid(s: &mut Sess<'_>, v: &[f32], [rows, cols]: [usize; 2], layout: Layout) -> DramTensor {
    let t = s.upload_bfp_laid(v, rows, cols, BfpFormat::Bfp8, layout);
    DramTensor::from_bfp(t.unwrap())
}

/// Whether page `p` of `got` is the exact sum over `a`'s page and `b`'s block `pid[p]`, at two rows
/// a page, every 37th column and the last.
fn is_exactly(got: &[u32], shape: Shape, a: &[f32], b: &[f32], pid: &[u32]) -> bool {
    let (k, n, bc) = (shape.a_cols(), shape.out_cols(), shape.b_dims()[1]);
    assert_eq!(got.len(), pid.len() * 32 * n);
    pid.iter().enumerate().all(|(p, &e)| {
        let first = e as usize * shape.block * 32;
        [p * 32 + p % 32, p * 32 + 31].into_iter().all(|i| {
            (0..n).step_by(37).chain([n - 1]).all(|j| {
                let at = |q: usize| match shape.mode {
                    Routed::Columns => q * bc + first + j,
                    Routed::Rows => (first + q) * bc + j,
                };
                let exact: f32 = (0..k).map(|q| a[i * k + q] * b[at(q)]).sum();
                f32::from_bits(got[i * n + j]) == exact
            })
        })
    })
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
        let page = 32 * n;
        // A skipped page's rows are undefined.
        let defined = |v: &[u32]| [&v[..used * page], &v[(pages - 1) * page..]].concat();

        // Values whose sums round, so the order they are added in shows.
        let bv = shape.b_values(29);
        let columns = laid(s, &bv, shape.b_dims(), Layout::ByColumn);
        let tiles = laid(s, &bv, shape.b_dims(), Layout::Interleaved);
        let at = s
            .upload(&unit_floats(31, pages * 32 * ac), pages * 32, ac)
            .unwrap();
        let want = product(s, shape, &at, &tiles, &pid, None).unwrap();
        for skip in [None, Some(EXPERTS)] {
            let what = format!("{mode:?}, blocks of {block}, skip {skip:?}");
            poison(s, shape, pages);
            let got = product(s, shape, &at, &columns, &pid, skip).unwrap();
            assert_eq!(defined(&got), defined(&want), "{what}");
            if skip.is_none() {
                assert_eq!(got, want, "{what}: every page read");
            }
            // Each unit's `[A, B, requests for them, ids' tiles]`.
            let mut count = |b| -> Vec<[u64; 4]> {
                bytes(s, shape, &at, b, &pid, skip)
                    .iter()
                    .map(|u| {
                        let ids = (u.read - u.a - u.b) / 4096;
                        [u.a, u.b, u.reads - ids, ids]
                    })
                    .collect()
            };
            let (now, was) = (count(&columns), count(&tiles));
            println!("MEASURE {what}: [A, B, requests, ids] a unit {was:?} -> {now:?}");
            for (now, was) in now.iter().zip(&was) {
                assert_eq!(now[..2], was[..2], "{what}: the same bytes");
                assert!(2 * now[2] < was[2], "{what}: fewer requests");
                assert_eq!(now[3], pages as u64 / 2, "{what}: an id a page");
                assert!(was[3] > pages as u64 / 2, "{what}: was an id a job");
            }
        }
        let got = product(s, shape, &at, &columns, &moved, None).unwrap();
        assert_ne!(got, want, "{mode:?}: the ids choose the blocks");

        // Replayed, as a model runs it.
        let ids = s.upload_bits(&pid, pages, 1, Elem::I32).unwrap();
        s.begin_trace().unwrap();
        let (f, out) = (Fidelity::HiFi2, Elem::F32);
        let c = s
            .matmul_grouped(
                &Grouped {
                    a: &at,
                    b: &columns,
                    pid: &ids,
                    block,
                    mode,
                    skip: None,
                },
                f,
                out,
            )
            .unwrap();
        let trace = s.end_trace().unwrap();
        poison(s, shape, pages);
        s.replay(trace).unwrap();
        let got = s.download(&c).unwrap();
        let got: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got, want, "{mode:?}: replayed");
        s.release_trace(trace).unwrap();
        for t in [c, ids, at, columns, tiles] {
            s.free(t).unwrap();
        }

        // Small integers: exact in BFP8, at every fidelity and in every partial sum.
        let whole = |v: Vec<f32>| -> Vec<f32> { v.iter().map(|x| (2.0 * x).round()).collect() };
        let (av, bv) = (
            whole(unit_floats(51, pages * 32 * ac)),
            whole(shape.b_values(53)),
        );
        let columns = laid(s, &bv, shape.b_dims(), Layout::ByColumn);
        let at = s.upload(&av, pages * 32, ac).unwrap();
        let got = product(s, shape, &at, &columns, &pid, None).unwrap();
        assert!(is_exactly(&got, shape, &av, &bv, &pid), "{mode:?}: exact");
        assert!(!is_exactly(&got, shape, &av, &bv, &moved), "{mode:?}: ids");
    });
}

/// Qwen4's `gate` and `up`: two columns a job, two a channel.
#[test]
fn qwen4_columns() {
    check(Routed::Columns, 16, 2048);
}

/// Qwen4's `down`.
#[test]
fn qwen4_rows() {
    check(Routed::Rows, 16, 2048);
}

/// A block of an odd number of columns: the last job has one, and blocks start on any channel.
#[test]
fn a_narrower_last_job() {
    check(Routed::Columns, 15, 2304);
}

/// Inkling's `down`, narrower: the longest `K` a job holds.
#[test]
fn inkling_rows() {
    check(Routed::Rows, 36, 800);
}
