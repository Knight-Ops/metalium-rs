//! Rows added at resident indices, in order (`Session::select_add_rows`): Burn's `select_add`
//! along rows, an embedding's gradient, with no index read by the host.
//!
//! Since `6d979e7` (2026-10-06) `float_select_add` kept its indices on the card by running
//! `scatter_add_native`'s mask loop, about twenty ops an index: 90% of the tt-mnist
//! transformer's ~2,860 ops a step (92 ms/step on card 1 against 9.2 before). It is now one op
//! (`tensor::select_add_rows_jobs`): a job a group of tile columns, and in it a block every 32
//! indices (the rows selected, the 32 additions made in order by one kernel,
//! `sfpu::add_by_index`, the sums scattered back), each block's reads waiting for the last block's
//! writes.
//!
//! The claims:
//! - **Bit for bit the host's sequential `+=`** over rows repeated up to every fifth index,
//!   untouched rows kept to the bit, ragged widths and row counts, more indices than a tile row,
//!   and the input left as it was.
//! - **The same bits as `Session::rows_add`** (the host-index route, gated by `step62`) over
//!   signed zeros, subnormals, infinities and NaN, where the host's `+=` is not the device's
//!   (subnormals).
//! - **In index order:** a row given `1.0` and twice `2^-24` stays `1.0` (each addition rounds to
//!   even); adding the values first would give `1 + 2^-23` (the negative control, computed).
//! - **Every index naming one row** (the longest chain of reads after writes): the host's
//!   sequential sum, which a read that overtook a write would lose an addition from.
//! - **An index outside the table** is the row select's `DOMAIN` (code 11).
//! - **Through Burn:** `select_assign(.., Add)` on `TtBackend` runs this op once, downloads
//!   nothing, and equals the host's loop.
//! - **In a trace,** captured and replayed over other indices, it is the op run fresh.

use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem, Eltwise, Pad};

fn with_session(f: impl FnOnce(&mut Sess<'_>)) {
    with_tiles(4, f);
}

/// `floats` with signed zeros, subnormals, infinities and NaN mixed in.
fn specials(seed: u64, n: usize) -> Vec<f32> {
    values(seed, n)
        .into_iter()
        .enumerate()
        .map(|(i, x)| match i % 37 {
            2 => -0.0,
            5 => 0.0,
            11 => f32::from_bits(0x0000_0042),
            17 => -f32::from_bits(0x0070_0000),
            23 => f32::INFINITY,
            29 => f32::NEG_INFINITY,
            31 => f32::NAN,
            33 => f32::MAX,
            _ => x,
        })
        .collect()
}

/// A sequence's positions, several sequences on end: whole tile rows, each written in one piece.
#[test]
fn rows_added_at_positions_are_the_host_s_sequential_sums() {
    with_session(|s| {
        let (vocab, cols, n) = (64usize, 160usize, 200usize);
        let (t, v) = (values(21, vocab * cols), values(22, n * cols));
        let idx: Vec<usize> = (0..n).map(|i| i % vocab).collect();
        let (dt, dv, di) = (
            s.upload(&t, vocab, cols).unwrap(),
            s.upload(&v, n, cols).unwrap(),
            index_row(s, &idx),
        );
        let got = s.select_add_rows(&dt, &di, &dv).unwrap();
        assert_same_bits(
            &s.download(&got).unwrap(),
            &sequential(&t, &v, &idx, cols),
            "200 positions of 64",
        );
    });
}

/// Small indices repeat: row 3 appears every fifth index.
fn repeating(vocab: usize, n: usize) -> Vec<usize> {
    (0..n)
        .map(|i| if i % 5 == 0 { 3 } else { (i * 13 + 7) % vocab })
        .collect()
}

fn index_row<T: tt_device::Transport>(s: &mut Session<T>, idx: &[usize]) -> DramTensor {
    let words: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
    s.upload_bits(&words, 1, idx.len(), Elem::I32).unwrap()
}

fn sequential(t: &[f32], v: &[f32], idx: &[usize], cols: usize) -> Vec<f32> {
    let mut want = t.to_vec();
    for (i, &r) in idx.iter().enumerate() {
        for c in 0..cols {
            want[r * cols + c] += v[i * cols + c];
        }
    }
    want
}

#[test]
fn rows_added_at_resident_indices_are_the_host_s_sequential_sums() {
    with_session(|s| {
        for (vocab, cols, n) in [(64usize, 64usize, 70usize), (100, 70, 37), (7, 3, 1)] {
            let t = values(vocab as u64 + 1, vocab * cols);
            let v = values(n as u64 + 2, n * cols);
            let idx = repeating(vocab, n);
            let (dt, dv, di) = (
                s.upload(&t, vocab, cols).unwrap(),
                s.upload(&v, n, cols).unwrap(),
                index_row(s, &idx),
            );
            let got = s.select_add_rows(&dt, &di, &dv).unwrap();
            assert_same_bits(
                &s.download(&got).unwrap(),
                &sequential(&t, &v, &idx, cols),
                &format!("{n} rows into [{vocab}, {cols}]"),
            );
            assert_same_bits(&s.download(&dt).unwrap(), &t, "the input");
            for x in [got, dt, dv, di] {
                s.free(x).unwrap();
            }
        }
    });
}

#[test]
fn specials_are_the_host_index_route_s_bits() {
    with_session(|s| {
        let (vocab, cols, n) = (40usize, 64usize, 45usize);
        let t = specials(3, vocab * cols);
        let v = specials(4, n * cols);
        let idx = repeating(vocab, n);
        let (dt, dv, di) = (
            s.upload(&t, vocab, cols).unwrap(),
            s.upload(&v, n, cols).unwrap(),
            index_row(s, &idx),
        );
        let got = s.select_add_rows(&dt, &di, &dv).unwrap();
        let want = s.rows_add(&dt, &idx, &dv).unwrap();
        assert_same_bits(
            &s.download(&got).unwrap(),
            &s.download(&want).unwrap(),
            "against Session::rows_add",
        );
    });
}

#[test]
fn a_repeated_row_takes_its_additions_in_index_order() {
    with_session(|s| {
        let cols = 32;
        let tiny = f32::powi(2.0, -24);
        // Row 2 starts at zero and takes 1, 2^-24 and -1, then 2^-24 and 2^-24 again from 1.
        let t = vec![0.0f32; 4 * cols];
        let mut v = Vec::new();
        for x in [1.0, tiny, -1.0, 1.0, tiny, tiny] {
            v.extend(std::iter::repeat_n(x, cols));
        }
        let idx = [2usize, 2, 2, 1, 1, 1];
        let (dt, dv, di) = (
            s.upload(&t, 4, cols).unwrap(),
            s.upload(&v, 6, cols).unwrap(),
            index_row(s, &idx),
        );
        let sum = s.select_add_rows(&dt, &di, &dv).unwrap();
        let got = s.download(&sum).unwrap();
        // In order: 0 + 1 + 2^-24 rounds to 1, and - 1 leaves 0.
        assert_same_bits(&got[2 * cols..3 * cols], &vec![0.0; cols], "row 2 in order");
        // In order: 1 + 2^-24 rounds to 1, twice.
        assert_same_bits(&got[cols..2 * cols], &vec![1.0; cols], "row 1 in order");
        // The controls, computed: the reverse order, and the values summed first, differ.
        assert_eq!(((0.0f32 - 1.0) + tiny) + 1.0, tiny, "the reverse order");
        assert_ne!(1.0f32 + (tiny + tiny), 1.0, "the values first");
    });
}

#[test]
fn every_index_naming_one_row_is_the_host_s_sequential_sum() {
    with_session(|s| {
        let (vocab, cols, n) = (8usize, 96usize, 100usize);
        let t = values(11, vocab * cols);
        let v = values(12, n * cols);
        let idx = vec![5usize; n];
        let (dt, dv, di) = (
            s.upload(&t, vocab, cols).unwrap(),
            s.upload(&v, n, cols).unwrap(),
            index_row(s, &idx),
        );
        let got = s.select_add_rows(&dt, &di, &dv).unwrap();
        assert_same_bits(
            &s.download(&got).unwrap(),
            &sequential(&t, &v, &idx, cols),
            "row 5, 100 times",
        );
    });
}

/// The rows past the last index add nothing, whatever they hold: every count of a last block's last group of four,
/// its indices naming row 0 (what an index's padding may read as), and the values' padding rows not zero.
#[test]
fn rows_past_the_last_index_add_nothing() {
    with_session(|s| {
        let (vocab, cols) = (6usize, 40usize);
        let three = Eltwise {
            kind: tt_kernels::kind::ADD_SCALAR,
            scalar: 3.0,
            scalar2: 0.0,
        };
        for n in [1usize, 2, 3, 5, 30, 31, 33, 34, 35] {
            let (t, idx) = (values(n as u64, vocab * cols), vec![0usize; n]);
            let low = s.upload(&values(7, n * cols), n, cols).unwrap();
            // The sum computes the padding too: it holds 3.0.
            let dv = s.eltwise(three, &low, None).unwrap();
            assert_ne!(
                dv.pad(),
                Pad::Zero,
                "the control: padding that could be added"
            );
            let v = s.download(&dv).unwrap();
            let (dt, di) = (s.upload(&t, vocab, cols).unwrap(), index_row(s, &idx));
            let got = s.select_add_rows(&dt, &di, &dv).unwrap();
            assert_same_bits(
                &s.download(&got).unwrap(),
                &sequential(&t, &v, &idx, cols),
                &format!("{n} rows, all into row 0"),
            );
        }
    });
}

#[test]
fn an_index_outside_the_table_is_domain() {
    with_session(|s| {
        let t = values(5, 10 * 32);
        let dt = s.upload(&t, 10, 32).unwrap();
        let dv = s.upload(&values(6, 3 * 32), 3, 32).unwrap();
        let di = index_row(s, &[1, 10, 2]);
        let _pending = s.select_add_rows(&dt, &di, &dv).unwrap();
        let err = s.sync().unwrap_err();
        assert!(err.to_string().contains("code 11"), "index 10 of 10: {err}");
    });
}

#[test]
fn a_captured_select_add_replays_with_the_indices_it_finds() {
    with_session(|s| {
        let (vocab, cols, n) = (48usize, 32usize, 9usize);
        let t = values(7, vocab * cols);
        let v = values(8, n * cols);
        let (dt, dv) = (
            s.upload(&t, vocab, cols).unwrap(),
            s.upload(&v, n, cols).unwrap(),
        );
        let first = repeating(vocab, n);
        let di = index_row(s, &first);
        s.begin_trace().unwrap();
        let out = s.select_add_rows(&dt, &di, &dv).unwrap();
        let id = s.end_trace().unwrap();
        assert_same_bits(
            &s.download(&out).unwrap(),
            &sequential(&t, &v, &first, cols),
            "the capture",
        );
        for seed in [3usize, 11] {
            let idx: Vec<usize> = (0..n).map(|i| (i * seed + seed) % vocab).collect();
            let words: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
            s.write_bits(&di, &words).unwrap();
            s.replay(id).unwrap();
            s.sync().unwrap();
            assert_same_bits(
                &s.download(&out).unwrap(),
                &sequential(&t, &v, &idx, cols),
                &format!("a replay over indices x{seed}"),
            );
        }
        s.release_trace(id).unwrap();
    });
}

// ---------------------------------------------------------------------------
// Burn: `select_assign(.., Add)` on the card.

use burn::tensor::{IndexingUpdateOp, Int, Tensor, TensorData};
use burn_tt::{tensor_traffic, TtBackend};
use tt_tests::backend::{with_tiles, Sess};
use tt_tests::burn_device::{jobs_run, with_device, Config};
use tt_tests::compare::assert_same_bits;
use tt_tests::data::floats_in;

fn values(seed: u64, n: usize) -> Vec<f32> {
    floats_in(seed, n, -2.0..2.0)
}

#[test]
fn select_add_through_burn_is_one_op_and_the_host_s_loop() {
    with_device(Config::default(), |d| {
        let (vocab, cols, n) = (50usize, 40usize, 33usize);
        let t = values(9, vocab * cols);
        let v = values(10, n * cols);
        let idx = repeating(vocab, n);
        let table =
            Tensor::<TtBackend, 2>::from_data(TensorData::new(t.clone(), [vocab, cols]), &d)
                .to_device(&d);
        let values = Tensor::<TtBackend, 2>::from_data(TensorData::new(v.clone(), [n, cols]), &d)
            .to_device(&d);
        let ids = Tensor::<TtBackend, 1, Int>::from_data(
            TensorData::new(idx.iter().map(|&i| i as i32).collect::<Vec<_>>(), [n]),
            &d,
        )
        .add_scalar(0);
        let before = (jobs_run("select_add_rows"), tensor_traffic().downloads);
        let out = table.select_assign(0, ids, values, IndexingUpdateOp::Add);
        let got = out.into_data().to_vec::<f32>().unwrap();
        assert_eq!(jobs_run("select_add_rows"), before.0 + 1, "the op ran once");
        assert_eq!(
            tensor_traffic().downloads,
            before.1 + 1,
            "only the result came down"
        );
        assert_same_bits(&got, &sequential(&t, &v, &idx, cols), "select_assign Add");
    });
}
