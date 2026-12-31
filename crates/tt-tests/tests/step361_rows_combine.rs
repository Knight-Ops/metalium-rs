//! A mixture of experts' combine from a `down` written as dense rows (`docs/guide/mixture-of-experts.md`):
//! `Session::matmul_grouped_dense` writes the grouped product's result with its rows
//! laid dense (`index::dense_rows_jobs`' layout, a slot of 1,024 datums for every 32 tile columns
//! of a row) and `Session::select_dense` picks each token's rows from it with no copy, one read of
//! up to 2 KB a pick where the tiles' face rows took two 64-byte reads a tile column.
//!
//! **Oracle.** Today's composed combine: the tiled grouped product (`Session::matmul_grouped`),
//! a token's picks selected from it by face rows (`Session::select_face_rows`) and added in pick
//! order from the first (`kind::ADD`). Bit for bit (both contracts: the product's datums are the
//! same, a select is a raw copy, and the adds are the same op on the same bits). And a host
//! model: each pick is the row the host indexes in the downloaded tiled product, bit for bit.
//!
//! **Cases.** A route table made on the host as `route_pages` makes one (`t` tokens, `k` distinct
//! experts each, a page of up to 32 picks an expert, `ceil(t k / 32) + E` pages, the last always
//! unused): `t` 37 (not a multiple of 32), unused slots whose rows of `A` are zero; pages that
//! name block 0 (computed, their rows the zero rows some picks are sent to, as a pick off the
//! card is) or a block past the weight's (`skip`, `route::Unused::Skipped`: read nothing, their
//! rows undefined and picked by nobody). `N` of 64 (one slot a row) and 1,056 (33 tile columns:
//! two slots a row, the second ragged, a run crossing a slot); one unit and eight. BFP8
//! weights, the performance contract's. Each select's padding is claimed zero and is.
//!
//! **Negative control.** Two picks' slots exchanged (tokens 0 and 1 of the first pick column):
//! that select, and the sum, differ from the oracle.
//!
//! **ttsim and silicon.** ttsim refuses the packer untilize (`step369_pack_rows`, divergence rows
//! 111 and 112), so on ttsim the session writes the rows as face rows (`tensor::RowsWrite::
//! FaceRows`: the kernel's tiles as ever, 64 writes a tile), which `Session::rows_write` takes
//! on a simulated transport. On the card it takes the untilize (`RowsWrite::Untilize`: the pack
//! role lays a run's tile row as 32 rows, 32 writes a run); the correctness arms there run both
//! writers against the oracle. The job lists of both writers -- reads unchanged entry for entry,
//! every datum written once to its slot from L1 the kernel packed -- are checked on the host
//! (`tt-kernels`' `dense_rows_writes_put_each_row_in_its_slot`).
//!
//! **Silicon** (card 0, each `#[ignore]`d with its command), in this order:
//! 1. first contacts, each alone, nothing checked: `silicon_probe_face_row_writes_isolated`
//!    (64-byte writes into dense slots), then `silicon_probe_untilized_product_isolated` (the
//!    untilize inside a product's pack role, and its row writes);
//! 2. correctness: `the_dense_combine_is_today_s`, `the_dense_combine_over_units_is_today_s`,
//!    `a_swapped_pick_mismatches`, `silicon_both_writers_are_today_s_combine`.
//!
//! All six passed on card 0 on 2026-12-22 (runs `1797922304`-`1797922311`): the untilize inside a
//! product's pack role and its row writes work on silicon, and both writers give today's combine.
//!
//! `cargo test --release -p tt-tests --test step361_rows_combine`

use tt_device::Transport;
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Eltwise, Grouped, Pad, Routed, RowsWrite};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Link<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Link<'a> = tt_kmd::Kmd;

fn with_units(units: usize, f: impl FnOnce(&mut Session<Link<'_>>)) {
    fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut s = Session::open(
            tt_device::Device::open(sim.transport()).unwrap(),
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    })
    .unwrap();
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

const EXPERTS: usize = 4;
const BLOCK: usize = 2;
const T: usize = 37;
const K: usize = 3;

/// A chunk's route table, as `route_pages` lays one out: each pick's slot (`[t][k]`), each page's
/// block, and which slots hold a pick.
struct Table {
    slots: Vec<[u32; K]>,
    pid: Vec<u32>,
    used: Vec<bool>,
}

/// Token `i`'s picks: `K` distinct experts. Pages of up to 32 picks an expert in token order, then
/// unused pages naming `unused_id` to `ceil(t K / 32) + E` (the last always unused). With
/// `off_card`, every fifth token's last pick is sent to the last slot (the zero row), as a pick
/// not on the card is.
fn table(unused_id: u32, off_card: bool) -> Table {
    let pages = (T * K).div_ceil(32) + EXPERTS;
    let mut slots = vec![[0u32; K]; T];
    let mut pid = Vec::new();
    let mut used = vec![false; pages * 32];
    for e in 0..EXPERTS {
        let picks: Vec<(usize, usize)> = (0..T)
            .flat_map(|i| (0..K).map(move |j| (i, j)))
            .filter(|&(i, j)| (i * 3 + j) % EXPERTS == e)
            .collect();
        for page in picks.chunks(32) {
            let p = pid.len();
            pid.push(e as u32);
            for (q, &(i, j)) in page.iter().enumerate() {
                slots[i][j] = (32 * p + q) as u32;
                used[32 * p + q] = true;
            }
        }
    }
    assert!(pid.len() < pages, "the last page unused");
    pid.resize(pages, unused_id);
    if off_card {
        for (i, s) in slots.iter_mut().enumerate() {
            if i % 5 == 0 {
                s[K - 1] = (32 * pages - 1) as u32;
            }
        }
    }
    Table { slots, pid, used }
}

fn same(got: &[u32], want: &[u32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!("{what}: datum {i}: {:#010x} vs {:#010x}", got[i], want[i]);
    }
}

const ADD: Eltwise = Eltwise {
    kind: tt_kernels::kind::ADD,
    scalar: 0.0,
    scalar2: 0.0,
};

/// The picks of each column of `slots` from `select`, and their sum in pick order from the first:
/// `(picks, sum)`, downloaded. With `zero_pad`, each pick claims zero padding, and has it.
fn combine<T: Transport>(
    s: &mut Session<T>,
    columns: &[&DramTensor],
    zero_pad: bool,
    mut select: impl FnMut(&mut Session<T>, &DramTensor) -> DramTensor,
) -> (Vec<Vec<u32>>, Vec<u32>) {
    let mut picks = Vec::new();
    let mut sum: Option<DramTensor> = None;
    for idx in columns {
        let r = select(s, idx);
        if zero_pad {
            assert_eq!(r.pad(), Pad::Zero, "a pick's padding is claimed zero");
            let padded = s.download_padded(&r).unwrap();
            // Rows past `t` in the last tile row are zero, as claimed.
            let n = r.cols.next_multiple_of(32);
            assert!(
                padded[T * n..].iter().all(|x| x.to_bits() == 0),
                "a pick's padding rows are zero"
            );
        }
        picks.push(s.download_bits(&r).unwrap());
        sum = Some(match sum {
            None => r,
            Some(y) => {
                let z = s.eltwise(ADD, &y, Some(&r)).unwrap();
                s.free(y).unwrap();
                s.free(r).unwrap();
                z
            }
        });
    }
    let sum = sum.expect("a pick");
    let out = s.download_bits(&sum).unwrap();
    s.free(sum).unwrap();
    (picks, out)
}

/// The face-row oracle's picks and sum, the host's picks, and the dense combine's picks and sum,
/// with `how` writing the rows (`None`: the session's own) and, with `swap`, the first pick
/// column's tokens 0 and 1 exchanged for the dense combine only.
#[allow(clippy::type_complexity)]
fn run<T: Transport>(
    s: &mut Session<T>,
    n: usize,
    skip: bool,
    how: Option<RowsWrite>,
    swap: bool,
) -> [(Vec<Vec<u32>>, Vec<u32>); 2] {
    let tb = match skip {
        true => table(EXPERTS as u32, false),
        false => table(0, true),
    };
    let pages = tb.pid.len();
    let kk = BLOCK * 32;
    let mut a = values(11 + n as u64, pages * 32 * kk);
    for (slot, &u) in tb.used.iter().enumerate() {
        if !u {
            a[slot * kk..][..kk].fill(0.0);
        }
    }
    let w = values(23, EXPERTS * kk * n);
    let at = s.upload(&a, pages * 32, kk).unwrap();
    let f = s.upload(&w, EXPERTS * kk, n).unwrap();
    let wt = s
        .store_bfp(&f, BfpFormat::of(TileFormat::BFP8).unwrap())
        .unwrap();
    s.free(f).unwrap();
    let pid = s.upload_bits(&tb.pid, pages, 1, Elem::I32).unwrap();
    let skip = skip.then_some(EXPERTS);
    let columns: Vec<DramTensor> = (0..K)
        .map(|j| {
            let col: Vec<u32> = tb.slots.iter().map(|s| s[j]).collect();
            s.upload_bits(&col, 1, T, Elem::I32).unwrap()
        })
        .collect();
    // Today's: the tiled product, face-row selects, the adds.
    let d = s
        .matmul_grouped(
            &Grouped {
                a: &at,
                b: &wt,
                pid: &pid,
                block: BLOCK,
                mode: Routed::Rows,
                skip,
            },
            Fidelity::HiFi2,
            Elem::F32,
        )
        .unwrap();
    let host = s.download_bits(&d).unwrap();
    let refs: Vec<&DramTensor> = columns.iter().collect();
    let today = combine(s, &refs, false, |s, idx| {
        s.select_face_rows(&d, idx).unwrap()
    });
    // The host's picks from the downloaded product.
    for (j, got) in today.0.iter().enumerate() {
        let want: Vec<u32> = tb
            .slots
            .iter()
            .flat_map(|sl| host[sl[j] as usize * n..][..n].to_vec())
            .collect();
        same(
            got,
            &want,
            &format!("N {n}: face-row pick {j} against the host"),
        );
    }
    s.free(d).unwrap();
    // The dense combine.
    s.set_rows_write(how);
    let dense = s
        .matmul_grouped_dense(
            &Grouped {
                a: &at,
                b: &wt,
                pid: &pid,
                block: BLOCK,
                mode: Routed::Rows,
                skip,
            },
            Fidelity::HiFi2,
        )
        .unwrap();
    assert_eq!([dense.rows, dense.cols], [pages * 32, n]);
    let swapped = swap.then(|| {
        let mut col: Vec<u32> = tb.slots.iter().map(|s| s[0]).collect();
        col.swap(0, 1);
        s.upload_bits(&col, 1, T, Elem::I32).unwrap()
    });
    let mut cols: Vec<&DramTensor> = columns.iter().collect();
    if let Some(sw) = &swapped {
        cols[0] = sw;
    }
    let now = combine(s, &cols, true, |s, idx| {
        s.select_dense(&dense, idx).unwrap()
    });
    s.set_rows_write(None);
    s.free_dense(dense).unwrap();
    for t in columns.into_iter().chain(swapped).chain([at, wt, pid]) {
        s.free(t).unwrap();
    }
    [today, now]
}

/// The dense combine against today's, every case on `units` units, with `how` (`None`: the
/// session's own).
fn is_today_s<T: Transport>(s: &mut Session<T>, units: usize, how: Option<RowsWrite>) {
    for n in [64usize, 33 * 32] {
        for skip in [false, true] {
            let what = format!("N {n}, skip {skip}, {units} units, {how:?}");
            let [(want_picks, want_sum), (picks, sum)] = run(s, n, skip, how, false);
            for (j, (got, want)) in picks.iter().zip(&want_picks).enumerate() {
                same(got, want, &format!("{what}: pick {j}"));
            }
            same(&sum, &want_sum, &format!("{what}: the sum"));
        }
    }
}

#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step361_rows_combine::the_dense_combine_is_today_s"
)]
fn the_dense_combine_is_today_s() {
    with_units(1, |s| {
        #[cfg(not(feature = "silicon"))]
        assert_eq!(s.rows_write(), RowsWrite::FaceRows, "ttsim's own writer");
        #[cfg(feature = "silicon")]
        assert_eq!(s.rows_write(), RowsWrite::Untilize, "the card's own writer");
        is_today_s(s, 1, None);
    });
}

#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step361_rows_combine::the_dense_combine_over_units_is_today_s"
)]
fn the_dense_combine_over_units_is_today_s() {
    with_units(8, |s| is_today_s(s, 8, None));
}

/// Negative control: tokens 0 and 1 of the first pick column exchanged in the dense combine
/// only. That pick and the sum mismatch; the other picks still match.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step361_rows_combine::a_swapped_pick_mismatches"
)]
fn a_swapped_pick_mismatches() {
    with_units(4, |s| {
        let n = 33 * 32;
        let [(want_picks, want_sum), (picks, sum)] = run(s, n, false, None, true);
        assert_ne!(picks[0], want_picks[0], "the swapped pick column differs");
        // Exactly tokens 0 and 1's rows, exchanged.
        assert_eq!(
            picks[0][..n],
            want_picks[0][n..2 * n],
            "token 0 has token 1's row"
        );
        assert_eq!(
            picks[0][n..2 * n],
            want_picks[0][..n],
            "token 1 has token 0's row"
        );
        assert_eq!(
            picks[0][2 * n..],
            want_picks[0][2 * n..],
            "the other tokens as they were"
        );
        for j in 1..K {
            same(&picks[j], &want_picks[j], &format!("pick {j} untouched"));
        }
        assert_ne!(sum, want_sum, "the sum differs");
    });
}

/// Both writers on the card, each against today's combine: the face rows (ttsim's) and the
/// untilize (the card's own).
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
            --include-ignored --filter step361_rows_combine::silicon_both_writers_are_today_s_combine"]
fn silicon_both_writers_are_today_s_combine() {
    for how in [RowsWrite::FaceRows, RowsWrite::Untilize] {
        with_units(8, |s| is_today_s(s, 8, Some(how)));
    }
}

/// One page's `[32, 32] @ [32, 64]` product written as dense rows by `how`, synced. Nothing
/// checked: a first contact.
#[cfg(feature = "silicon")]
fn probe(how: RowsWrite) {
    with_units(1, |s| {
        let a = s.upload(&values(3, 32 * 32), 32, 32).unwrap();
        let w = s.upload(&values(5, 32 * 64), 32, 64).unwrap();
        let pid = s.upload_bits(&[0], 1, 1, Elem::I32).unwrap();
        s.set_rows_write(Some(how));
        let dense = s
            .matmul_grouped_dense(
                &Grouped {
                    a: &a,
                    b: &w,
                    pid: &pid,
                    block: 1,
                    mode: Routed::Rows,
                    skip: None,
                },
                Fidelity::HiFi4,
            )
            .unwrap();
        s.sync().unwrap();
        s.free_dense(dense).unwrap();
        for t in [a, w, pid] {
            s.free(t).unwrap();
        }
    });
}

/// First contact, alone: the face rows' 64-byte writes from a product's output slots into dense
/// slots (no new pack program).
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
            --include-ignored --filter step361_rows_combine::silicon_probe_face_row_writes_isolated"]
fn silicon_probe_face_row_writes_isolated() {
    probe(RowsWrite::FaceRows);
}

/// First contact, alone: the packer untilize inside a product's pack role (`matmul::PackLayout::
/// Rows`) and its row writes (up to 4 KB, from a row-major block).
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
            --include-ignored --filter step361_rows_combine::silicon_probe_untilized_product_isolated"]
fn silicon_probe_untilized_product_isolated() {
    probe(RowsWrite::Untilize);
}
