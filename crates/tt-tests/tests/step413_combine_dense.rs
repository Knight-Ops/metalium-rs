//! The MoE combine as one op (`docs/plans/row-layout.md` Phase 2, stage 3):
//! `Session::combine_dense` sums, in pick order from the first, the rows each token's picks name
//! in a product laid dense (`Session::matmul_grouped_dense`, `Session::dense_rows`). Per block of
//! 32 tokens by up to `w` tile columns, B reads each pick's rows in one read a row into a row-major
//! block (`SELECT_ROWS_DENSE`), the unpacker tileizes it into `Dst` (`Tileize_mode`), the SFPU
//! adds it to the running sum (`kind::ADD`'s program, `sfpu::ops::add_code_at`), and the packer
//! packs the sum in face order once (`datapath::pack_face_order_body`): no pick is written out.
//!
//! Card 0 (2026-12-22): the isolated probe and every arm passed, a Qwen4 chunk included (runs
//! `1797935051`-`1797935062`).
//!
//! **Oracles**, both bit for bit, F32:
//! - today's combine, as stages 1-2 run it: each pick column selected from the same dense rows
//!   (`Session::select_dense`) and added in pick order from the first (`kind::ADD`, the running
//!   sum the first operand, `Session::eltwise`: burn-tt's `float_add` on F32);
//! - a host model: the rows the host indexes in its own table, summed by the SFPU interpreter
//!   running `kind::ADD`'s element-wise program (`sfpu::ops::program_for`) a tile at a time.
//!
//! **Cases.** Rows of signed zeros, NaNs (one with a payload), infinities, subnormals, the
//! largest and least normals and normals of mixed magnitude; planted picks whose sum is `-0.0`
//! (eight `-0.0`s: pick 0 is a copy, not `0 + r0`), `NaN` (`inf + -inf`) and a sum that is not
//! associative (`1e8`, `-1e8`, `1`). `k` 8 (Qwen4's) at `H` 2,048 (64 tile columns, two dense
//! slots), 1,056 (33 tile columns, a slot of one) and 64, and 1,000 (ragged columns); `k` 1 and
//! 3; `t` 5, 32, 37 (a ragged tile row: its padding rows read a zeroed tile) and 64; one unit and
//! eight. The output's padding rows are zero and claimed so; a trace replays the op with the
//! picks and the table it finds.
//!
//! **Negative controls.**
//! - Token 0's picks 1 and 2 exchanged: its sum mismatches today's (F32 addition is not
//!   associative), and is the host's for the exchanged order; every other token is unchanged.
//! - `tensor::CombineProbe::TileizeOff` (the unpacker reads 1,024 contiguous datums, not 32 rows
//!   at the pitch) and `FaceOrderOff` (a plain pack of the row-major sum): each mismatches.
//! - Refusals: a pick at the table's row count, or negative, is `DOMAIN` (mover code 11); F32
//!   picks and more than 32 picks a token are refused by name before any work.
//!
//! **Silicon** (card 0, each `#[ignore]`d with its command), in this order:
//! 1. first contact, alone, nothing checked: `silicon_probe_combine_isolated` (the fused kernel:
//!    tileize into `Dst`, the SFPU add, the face-order pack, in one program set);
//! 2. correctness: `the_fused_combine_is_today_s_and_the_host_s`,
//!    `the_fused_combine_over_units_is_today_s_and_the_host_s`, `a_swapped_pick_order_mismatches`,
//!    `the_tileize_and_the_face_order_are_each_needed`, `a_trace_replays_the_combine_with_what_it_finds`,
//!    `a_pick_outside_the_table_is_domain`, `what_the_combine_refuses_by_name`,
//!    `silicon_a_qwen4_chunk_is_today_s` (1,024 tokens, `k` 8, `H` 2,048, 120 units).
//!
//! `cargo test --release -p tt-tests --test step413_combine_dense`

use tt_device::Transport;
use tt_kernels::index::DenseRows;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::interp::Vector;
use tt_kernels::sfpu::{kernel, ops};
use tt_kernels::tensor::{probe_combine_dense, CombineProbe, DramTensor, Elem, Eltwise, Pad};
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

const ADD: Eltwise = Eltwise {
    kind: tt_kernels::kind::ADD,
    scalar: 0.0,
    scalar2: 0.0,
};

/// Rows `0..PLANTED` of every table: `+0.0`, `-0.0`, `+inf`, `-inf`, `1e8`, `-1e8`, `1.0`.
const PLANTED: usize = 7;
const PLANT: [u32; PLANTED] = [
    0x0000_0000,
    0x8000_0000,
    0x7f80_0000,
    0xff80_0000,
    0x4cbe_bc20, // 1e8
    0xccbe_bc20, // -1e8
    0x3f80_0000,
];

/// Datums every seventh of which is one of these.
const SPECIAL: [u32; 12] = [
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x0000_0001, // the least subnormal
    0x807f_ffff, // the largest negative subnormal
    0x0080_0000, // the least normal
    0x7f7f_ffff, // f32::MAX
    0xff7f_ffff, // f32::MIN
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // NaN
    0x7fc1_2345, // a quiet NaN with a payload
    0xffc0_0001, // a negative NaN with a payload
];

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 24
}

/// A `[rows, n]` table: the planted rows, then datums of mixed magnitude and sign with the
/// special values among them.
fn table_bits(seed: u64, rows: usize, n: usize) -> Vec<u32> {
    let mut s = seed | 1;
    (0..rows * n)
        .map(|i| match i / n {
            r if r < PLANTED => PLANT[r],
            _ => {
                let v = lcg(&mut s);
                match v % 7 {
                    0 => SPECIAL[(v / 7) as usize % SPECIAL.len()],
                    _ => {
                        let exp = 100 + (v >> 8) % 50;
                        ((v >> 40) as u32 & 1) << 31 | (exp as u32) << 23 | (v as u32 & 0x7f_ffff)
                    }
                }
            }
        })
        .collect()
}

/// `[t, k]` picks: random rows past the planted ones, except token 0 (`1e8`, `-1e8`, `1`, then
/// `+0.0`s: a sum whose order matters), token 1 (all `-0.0`), token 2 (`+inf`, `-inf`, ...) and
/// the last token (the last row and the first random row).
fn picks(seed: u64, rows: usize, t: usize, k: usize) -> Vec<Vec<u32>> {
    let mut s = seed | 1;
    let mut p: Vec<Vec<u32>> = (0..t)
        .map(|_| {
            (0..k)
                .map(|_| (PLANTED + lcg(&mut s) as usize % (rows - PLANTED)) as u32)
                .collect()
        })
        .collect();
    let plant = |p: &mut Vec<Vec<u32>>, i: usize, rows: &[u32]| {
        if i < t {
            for (j, &r) in rows.iter().enumerate().take(k) {
                p[i][j] = r;
            }
        }
    };
    plant(&mut p, 0, &[4, 5, 6, 0, 0, 0, 0, 0, 0, 0]);
    plant(&mut p, 1, &[1; 32]);
    plant(&mut p, 2, &[2, 3]);
    plant(&mut p, t - 1, &[rows as u32 - 1, PLANTED as u32]);
    p
}

/// The host's combine: each token's picked rows of `table` summed in pick order from the first by
/// the SFPU interpreter running `kind::ADD`'s element-wise program, `[t, n]`.
fn host_combine(table: &[u32], n: usize, picks: &[Vec<u32>]) -> Vec<u32> {
    let (_, add) = ops::program_for(tt_kernels::kind::ADD, [0.0; 2], ops::Broadcast::None).unwrap();
    let k = picks[0].len();
    let column = |j: usize| -> Vec<u32> {
        picks
            .iter()
            .flat_map(|p| table[p[j] as usize * n..][..n].to_vec())
            .collect()
    };
    let mut sum = column(0);
    for j in 1..k {
        let pick = column(j);
        let mut next = Vec::with_capacity(sum.len());
        for (a, b) in sum.chunks(1024).zip(pick.chunks(1024)) {
            let (mut a, mut b) = (a.to_vec(), b.to_vec());
            a.resize(1024, 0);
            b.resize(1024, 0);
            let mut v = Vector::new();
            v.put_tile(kernel::A_ROW as usize, &a);
            v.put_tile(kernel::B_ROW as usize, &b);
            v.run(&add).unwrap();
            next.extend(v.tile(kernel::OUT_ROW as usize));
        }
        next.truncate(sum.len());
        sum = next;
    }
    sum
}

fn same(got: &[u32], want: &[u32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!("{what}: datum {i}: {:#010x} vs {:#010x}", got[i], want[i]);
    }
}

fn upload_picks<T: Transport>(s: &mut Session<T>, picks: &[Vec<u32>]) -> DramTensor {
    let flat: Vec<u32> = picks.iter().flatten().copied().collect();
    s.upload_bits(&flat, picks.len(), picks[0].len(), Elem::I32)
        .unwrap()
}

/// Today's combine from `dense`: each pick column selected (`Session::select_dense`) and added in
/// pick order from the first, downloaded.
fn today<T: Transport>(s: &mut Session<T>, dense: &DenseRows, picks: &[Vec<u32>]) -> Vec<u32> {
    let mut sum: Option<DramTensor> = None;
    for j in 0..picks[0].len() {
        let col: Vec<u32> = picks.iter().map(|p| p[j]).collect();
        let idx = s.upload_bits(&col, 1, col.len(), Elem::I32).unwrap();
        let r = s.select_dense(dense, &idx).unwrap();
        s.free(idx).unwrap();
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
    let sum = sum.unwrap();
    let out = s.download_bits(&sum).unwrap();
    s.free(sum).unwrap();
    out
}

/// The fused combine of `picks` from `dense`, downloaded, its padding rows checked zero.
fn fused<T: Transport>(s: &mut Session<T>, dense: &DenseRows, picks: &[Vec<u32>]) -> Vec<u32> {
    let p = upload_picks(s, picks);
    let out = s.combine_dense(dense, &p).unwrap();
    s.free(p).unwrap();
    let (t, n) = (picks.len(), dense.cols);
    assert_eq!([out.rows, out.cols], [t, n]);
    // A select's claim: the table's zero padding summed is zero.
    assert_eq!(dense.pad, Pad::Zero, "an upload's dense rows");
    assert_eq!(out.pad(), Pad::Zero, "the padding claim of a select's");
    // Rows past `t` in the last tile row are zero.
    let padded = s.download_padded(&out).unwrap();
    let wide = n.next_multiple_of(32);
    assert!(
        padded[t * wide..t.next_multiple_of(32) * wide]
            .iter()
            .all(|x| x.to_bits() == 0),
        "the padding rows are +0.0"
    );
    let bits = s.download_bits(&out).unwrap();
    s.free(out).unwrap();
    bits
}

/// One case: a `[rows, n]` table laid dense, `t` tokens' `k` picks; the fused combine against
/// today's and the host's.
fn case<T: Transport>(s: &mut Session<T>, units: usize, k: usize, n: usize, t: usize) {
    let what = format!("k {k}, H {n}, t {t}, {units} units");
    let rows = 40;
    let bits = table_bits(n as u64 * 31 + k as u64, rows, n);
    let table = s.upload_bits(&bits, rows, n, Elem::F32).unwrap();
    let dense = s.dense_rows(&table).unwrap();
    let p = picks(t as u64 * 7 + k as u64, rows, t, k);
    let want = host_combine(&bits, n, &p);
    let got = fused(s, &dense, &p);
    same(&got, &want, &format!("{what}: against the host"));
    same(
        &got,
        &today(s, &dense, &p),
        &format!("{what}: against today's"),
    );
    // The plants: `-0.0` kept, `inf + -inf` a NaN, the order-dependent sum `1.0`.
    if k >= 2 {
        assert!(
            got[n..2 * n].iter().all(|&x| x == 0x8000_0000),
            "{what}: -0.0"
        );
        assert!(f32::from_bits(got[2 * n]).is_nan(), "{what}: inf + -inf");
    }
    if k >= 3 {
        assert_eq!(f32::from_bits(got[0]), 1.0, "{what}: (1e8 - 1e8) + 1");
    }
    // The inputs are as they were.
    same(&s.download_bits(&table).unwrap(), &bits, &what);
    s.free_dense(dense).unwrap();
    s.free(table).unwrap();
}

#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::the_fused_combine_is_today_s_and_the_host_s"
)]
fn the_fused_combine_is_today_s_and_the_host_s() {
    with_units(1, |s| {
        for (k, n, t) in [(8, 64, 37), (1, 64, 37), (3, 96, 5), (8, 1000, 32)] {
            case(s, 1, k, n, t);
        }
    });
}

#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::the_fused_combine_over_units_is_today_s_and_the_host_s"
)]
fn the_fused_combine_over_units_is_today_s_and_the_host_s() {
    with_units(8, |s| {
        for (k, n, t) in [(8, 2048, 32), (8, 33 * 32, 37), (8, 64, 64)] {
            case(s, 8, k, n, t);
        }
    });
}

/// Negative control: token 0's picks 1 and 2 exchanged (`1e8`, `1`, `-1e8`: `0.0`, where the
/// order given makes `1.0`). Its sum mismatches today's for the order given and is the host's for
/// the order exchanged; every other token's is unchanged.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::a_swapped_pick_order_mismatches"
)]
fn a_swapped_pick_order_mismatches() {
    with_units(4, |s| {
        let (k, n, t, rows) = (8, 64, 37, 40);
        let bits = table_bits(5, rows, n);
        let table = s.upload_bits(&bits, rows, n, Elem::F32).unwrap();
        let dense = s.dense_rows(&table).unwrap();
        let p = picks(9, rows, t, k);
        let mut swapped = p.clone();
        swapped[0].swap(1, 2);
        let want = today(s, &dense, &p);
        let got = fused(s, &dense, &swapped);
        assert_ne!(got[..n], want[..n], "token 0's sum differs");
        assert_eq!(f32::from_bits(got[0]), 0.0, "(1e8 + 1) - 1e8");
        same(&got[n..], &want[n..], "every other token's sum as it was");
        same(
            &got,
            &host_combine(&bits, n, &swapped),
            "the host's for the order exchanged",
        );
        s.free_dense(dense).unwrap();
        s.free(table).unwrap();
    });
}

/// Negative controls: the unpacker without `Tileize_mode` (1,024 contiguous datums from each
/// block's first, not 32 rows at the pitch) and the packer without face order (the row-major
/// sum packed as it lies) each mismatch; with the probe off again, the op matches.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::the_tileize_and_the_face_order_are_each_needed"
)]
fn the_tileize_and_the_face_order_are_each_needed() {
    with_units(2, |s| {
        let (k, n, t, rows) = (3, 96, 32, 40);
        let bits = table_bits(3, rows, n);
        let table = s.upload_bits(&bits, rows, n, Elem::F32).unwrap();
        let dense = s.dense_rows(&table).unwrap();
        let p = picks(4, rows, t, k);
        let want = host_combine(&bits, n, &p);
        for probe in [CombineProbe::TileizeOff, CombineProbe::FaceOrderOff] {
            probe_combine_dense(probe);
            let got = fused(s, &dense, &p);
            probe_combine_dense(CombineProbe::Off);
            assert_ne!(got, want, "{probe:?} mismatches");
        }
        same(&fused(s, &dense, &p), &want, "the probe off");
        s.free_dense(dense).unwrap();
        s.free(table).unwrap();
    });
}

/// The capture lays the table dense and combines; each replay finds another table and other
/// picks.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::a_trace_replays_the_combine_with_what_it_finds"
)]
fn a_trace_replays_the_combine_with_what_it_finds() {
    with_units(4, |s| {
        let (k, n, t, rows) = (8, 64, 37, 40);
        let first = table_bits(1, rows, n);
        let table = s.upload_bits(&first, rows, n, Elem::F32).unwrap();
        let p = picks(1, rows, t, k);
        let dp = upload_picks(s, &p);
        s.begin_trace().unwrap();
        let dense = s.dense_rows(&table).unwrap();
        let out = s.combine_dense(&dense, &dp).unwrap();
        let tr = s.end_trace().unwrap();
        same(
            &s.download_bits(&out).unwrap(),
            &host_combine(&first, n, &p),
            "captured",
        );
        for seed in 2..4u64 {
            let bits = table_bits(seed * 99, rows, n);
            let p = picks(seed, rows, t, k);
            s.write_bits(&table, &bits).unwrap();
            s.write_bits(&dp, &p.iter().flatten().copied().collect::<Vec<_>>())
                .unwrap();
            s.replay(tr).unwrap();
            same(
                &s.download_bits(&out).unwrap(),
                &host_combine(&bits, n, &p),
                &format!("replay {seed}"),
            );
        }
        s.release_trace(tr).unwrap();
    });
}

/// Negative controls: a pick at the table's row count, or negative, is `DOMAIN` from the mover
/// (code 11), though row 40 of a 40-row table's dense copy would be a place in its region.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::a_pick_outside_the_table_is_domain"
)]
fn a_pick_outside_the_table_is_domain() {
    for invalid in [40u32, u32::MAX] {
        with_units(1, |s| {
            let (k, n, t, rows) = (8, 64, 37, 40);
            let table = s
                .upload_bits(&table_bits(2, rows, n), rows, n, Elem::F32)
                .unwrap();
            let dense = s.dense_rows(&table).unwrap();
            let mut p = picks(2, rows, t, k);
            p[3][5] = invalid;
            let dp = upload_picks(s, &p);
            let _pending = s.combine_dense(&dense, &dp).unwrap();
            let err = s.sync().unwrap_err().to_string();
            assert!(err.contains("code 11"), "pick {invalid:#x}: {err}");
        });
    }
}

/// [`a_pick_outside_the_table_is_domain`] over eight units: the units whose blocks read the bad
/// pick refuse, every other unit finishes or waits at the op's barrier for them, and the sync
/// reports `DOMAIN` (code 11), where it reported the first waiting unit's time-out, after ttsim's
/// whole budget (`DataMover::drain_watching`). On silicon the session then computes again. The
/// refusal comes inside the launched pair, and the refusing tiles' unpack thread stays in its wait,
/// which ttsim's reset does not clear (divergence row 115, as on one unit): there it stops.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::a_pick_outside_the_table_over_units_is_domain"
)]
fn a_pick_outside_the_table_over_units_is_domain() {
    with_units(8, |s| {
        let (k, n, t, rows) = (8, 2048, 64, 40);
        let table = s
            .upload_bits(&table_bits(2, rows, n), rows, n, Elem::F32)
            .unwrap();
        let dense = s.dense_rows(&table).unwrap();
        let mut p = picks(2, rows, t, k);
        let good = p[50][5];
        p[50][5] = rows as u32;
        let dp = upload_picks(s, &p);
        let _pending = s.combine_dense(&dense, &dp).unwrap();
        let err = s.sync().unwrap_err().to_string();
        assert!(err.contains("code 11"), "{err}");
        if s.device().transport().is_simulated() {
            return;
        }
        p[50][5] = good;
        same(
            &fused(s, &dense, &p),
            &host_combine(&table_bits(2, rows, n), n, &p),
            "after the refusal",
        );
    });
}

/// What the op refuses by name, before any work: F32 picks, and more than 32 picks a token (one
/// row of an index tile).
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
              --include-ignored --filter step413_combine_dense::what_the_combine_refuses_by_name"
)]
fn what_the_combine_refuses_by_name() {
    with_units(1, |s| {
        let (n, t, rows) = (64, 37, 40);
        let table = s
            .upload_bits(&table_bits(6, rows, n), rows, n, Elem::F32)
            .unwrap();
        let dense = s.dense_rows(&table).unwrap();
        let f32_picks = s.upload(&vec![1.0; t * 8], t, 8).unwrap();
        let err = s.combine_dense(&dense, &f32_picks).unwrap_err().to_string();
        assert!(err.contains("picks"), "F32 picks: {err}");
        let wide = upload_picks(s, &picks(6, rows, t, 33));
        let err = s.combine_dense(&dense, &wide).unwrap_err().to_string();
        assert!(err.contains("k 1 to 32"), "33 picks: {err}");
        // The session goes on.
        let p = picks(7, rows, t, 8);
        let bits = table_bits(6, rows, n);
        same(
            &fused(s, &dense, &p),
            &host_combine(&bits, n, &p),
            "after the refusals",
        );
        for d in [f32_picks, wide] {
            s.free(d).unwrap();
        }
        s.free_dense(dense).unwrap();
        s.free(table).unwrap();
    });
}

/// A Qwen4 layer chunk's combine on the card's 120 units: 1,024 tokens, 8 picks of 2,048 columns
/// from a 9,216-row product laid dense, against today's and the host's.
#[test]
#[cfg_attr(not(feature = "silicon"), ignore = "a chunk's shape: card only")]
fn silicon_a_qwen4_chunk_is_today_s() {
    with_units(120, |s| {
        let (k, n, t, rows) = (8, 2048, 1024, 9216);
        let bits = table_bits(8, rows, n);
        let table = s.upload_bits(&bits, rows, n, Elem::F32).unwrap();
        let dense = s.dense_rows(&table).unwrap();
        let p = picks(8, rows, t, k);
        let got = fused(s, &dense, &p);
        same(
            &got,
            &host_combine(&bits, n, &p),
            "a chunk: against the host",
        );
        same(&got, &today(s, &dense, &p), "a chunk: against today's");
        s.free_dense(dense).unwrap();
        s.free(table).unwrap();
    });
}

/// First contact, alone: one block of the fused kernel (tileize into `Dst`, the SFPU add, the
/// face-order pack), synced. Nothing checked.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "UNVERIFIED on silicon: cargo xtask silicon --release --profile --device 0 \
            --include-ignored --filter step413_combine_dense::silicon_probe_combine_isolated"]
fn silicon_probe_combine_isolated() {
    with_units(1, |s| {
        let (k, n, t, rows) = (2, 64, 32, 40);
        let table = s
            .upload_bits(&table_bits(1, rows, n), rows, n, Elem::F32)
            .unwrap();
        let dense = s.dense_rows(&table).unwrap();
        let dp = upload_picks(s, &picks(1, rows, t, k));
        let out = s.combine_dense(&dense, &dp).unwrap();
        s.sync().unwrap();
        for d in [out, dp] {
            s.free(d).unwrap();
        }
        s.free_dense(dense).unwrap();
        s.free(table).unwrap();
    });
}
