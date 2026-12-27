//! Expand once (`docs/plans/roadmap.md`, 2026-12-22): a row gather (`tensor::gather_rows`, which
//! every materialized `expand` is) read each output tile's 64 face rows, one mover `READ` each,
//! whatever its rows were. A broadcast's tiles repeat. Now an output tile whose 32 rows are one
//! aligned source tile's, in order, is one read of the tile's data, and an output tile whose rows
//! and column a slot of its batch already holds is not read at all: NC writes that slot again.
//! Tile rows that repeat are dealt a column at a time, so a unit's batches meet their repeats.
//! Movement only, so the same bytes under both numeric contracts.
//!
//! The claims, on ttsim (eight units):
//! - **The same bytes.** Gathers of two sources' raw bits (NaN payloads, infinities, subnormals,
//!   negative zeros: any bit pattern) with rows repeated, unordered, whole tiles permuted, whole
//!   tiles repeated, and ragged (row counts not a multiple of 32, a ragged width), equal the
//!   host's indexing bit for bit. A ragged gather still declares and holds zero padding
//!   (`Pad::Zero`, every padding datum of its raw tiles zero), and a hole still leaves the claim
//!   undefined.
//! - **Fewer entries.** B's lists, from a one-op trace: whole tiles one entry a tile, a repeated
//!   row a few entries for a column's tiles, and unordered rows at least one entry a face row, as
//!   before.
//! - **Burn's expands.** `expand` of a scalar, a row, a column and a block of whole tiles on
//!   `TtBackend`, made a matrix (a row gather ran), equal burn-flex bit for bit.
//! - **Negative control.** A near miss of each fast path (one row of a repeated pattern, or of a
//!   whole tile, changed) is not taken for the pattern: its output is the host's for the near miss,
//!   and differs from the pattern's at exactly that row.

#![cfg(not(feature = "silicon"))]

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad, GATHER_HOLE};
use tt_tests::burn_device::{with_device, Config};
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const UNITS: usize = 8;

/// Two sources' rows.
const SOURCE_ROWS: usize = 96;

fn with_session(f: impl FnOnce(&mut Session<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// `n` datums of raw bits, with the values a copy must not touch among them.
fn raw_bits(seed: u64, n: usize) -> Vec<u32> {
    const SPECIAL: [u32; 8] = [
        0x7fc0_1234, // a quiet NaN with a payload
        0xff80_0001, // a signalling NaN
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x8000_0000, // -0
        0x0000_0001, // the least subnormal
        0x807f_ffff, // a negative subnormal
        0x7f7f_ffff, // the largest finite
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if i % 13 == 5 {
                SPECIAL[(i / 13) % SPECIAL.len()]
            } else {
                (s >> 32) as u32
            }
        })
        .collect()
}

/// The host's gather of `sources` (`[SOURCE_ROWS, cols]` each); a hole is `None`.
fn host_gather(sources: &[Vec<u32>], rows: &[(usize, usize)], cols: usize) -> Vec<Option<u32>> {
    rows.iter()
        .flat_map(|&(k, r)| {
            (0..cols).map(move |c| (k != GATHER_HOLE).then(|| sources[k][r * cols + c]))
        })
        .collect()
}

/// The first datum where `got` is not `want` (a hole matches anything), as `(row, message)`.
fn mismatch(got: &[u32], want: &[Option<u32>], cols: usize) -> Option<(usize, String)> {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .position(|(g, w)| w.is_some_and(|w| w != *g))
        .map(|i| {
            (
                i / cols,
                format!(
                    "row {} column {}: {:#010x}, not {:#010x}",
                    i / cols,
                    i % cols,
                    got[i],
                    want[i].unwrap()
                ),
            )
        })
}

/// Every padding datum of `t`'s raw tiles (past its last row or column), as bits.
fn padding(s: &mut Session<LibTtsim<'_>>, t: &DramTensor) -> Vec<u32> {
    let raw = s.download_padded(t).unwrap();
    let w = t.cols.div_ceil(32) * 32;
    raw.chunks(w)
        .enumerate()
        .flat_map(|(r, row)| {
            row.iter()
                .enumerate()
                .filter(move |&(c, _)| r >= t.rows || c >= t.cols)
                .map(|(_, &v)| v.to_bits())
        })
        .collect()
}

/// B's (the reader's) entries over every unit for one gather, from a one-op trace.
fn reader_entries(
    s: &mut Session<LibTtsim<'_>>,
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    cols: usize,
) -> usize {
    s.begin_trace().unwrap();
    let out = s.gather_rows(sources, rows, cols).unwrap();
    let id = s.end_trace().unwrap();
    let reads: usize = s
        .trace_sections(id)
        .unwrap()
        .iter()
        .map(|u| u.iter().step_by(2).map(|&n| n as usize).sum::<usize>())
        .sum();
    s.release_trace(id).unwrap();
    s.free(out).unwrap();
    reads
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expect {
    /// At least one entry a face row: nothing repeats.
    FaceRows,
    /// At most a few entries an output tile.
    Fewer,
}

/// A case: its name, rows, width, and what its entries must be.
struct Case {
    what: &'static str,
    rows: Vec<(usize, usize)>,
    cols: usize,
    expect: Expect,
}

fn cases() -> Vec<Case> {
    let tile_perm = [2usize, 0, 1];
    vec![
        Case {
            what: "one row repeated (a row's broadcast)",
            rows: vec![(0, 5); 1024],
            cols: 64,
            expect: Expect::Fewer,
        },
        Case {
            what: "rows in no order (an embedding's lookup)",
            rows: (0..160)
                .map(|i| (i % 2, (i * 37 + 11) % SOURCE_ROWS))
                .collect(),
            cols: 64,
            expect: Expect::FaceRows,
        },
        Case {
            what: "whole tiles permuted",
            rows: (0..96)
                .map(|i| (1, tile_perm[i / 32] * 32 + i % 32))
                .collect(),
            cols: 128,
            expect: Expect::Fewer,
        },
        Case {
            what: "a whole tile repeated (a block's broadcast)",
            rows: (0..256).map(|i| (0, 32 + i % 32)).collect(),
            cols: 64,
            expect: Expect::Fewer,
        },
        Case {
            what: "a whole tile repeated, ragged rows and width",
            rows: (0..200).map(|i| (1, i % 32)).collect(),
            cols: 72,
            expect: Expect::Fewer,
        },
        Case {
            what: "a row pattern repeated, ragged (two sources)",
            rows: (0..650)
                .map(|i| (i % 2, (i % 32) * 3 % SOURCE_ROWS))
                .collect(),
            cols: 100,
            expect: Expect::Fewer,
        },
    ]
}

#[test]
fn gathers_with_repeats_are_the_host_s_rows_bit_for_bit_in_fewer_entries() {
    with_session(|s| {
        for case in cases() {
            let cols = case.cols;
            let host: Vec<Vec<u32>> = (0..2)
                .map(|k| raw_bits((k * 7 + cols) as u64, SOURCE_ROWS * cols))
                .collect();
            let src: Vec<DramTensor> = host
                .iter()
                .map(|h| s.upload_bits(h, SOURCE_ROWS, cols, Elem::F32).unwrap())
                .collect();
            let sources: Vec<&DramTensor> = src.iter().collect();
            let out = s.gather_rows(&sources, &case.rows, cols).unwrap();
            let got = s.download_bits(&out).unwrap();
            let want = host_gather(&host, &case.rows, cols);
            if let Some((_, e)) = mismatch(&got, &want, cols) {
                panic!("{}: {e}", case.what);
            }
            if case.rows.len() % 32 != 0 {
                assert_eq!(out.pad(), Pad::Zero, "{}: declared zero", case.what);
                let pad = padding(s, &out);
                assert!(
                    pad.iter().all(|&b| b == 0),
                    "{}: a padding datum is not zero",
                    case.what
                );
            }
            s.free(out).unwrap();
            let entries = reader_entries(s, &sources, &case.rows, cols);
            let tiles = case.rows.len().div_ceil(32) * cols.div_ceil(32);
            let face_rows = 2 * case.rows.len() * cols.div_ceil(32);
            println!(
                "{}: {tiles} output tiles, {face_rows} face rows, {entries} B entries",
                case.what
            );
            match case.expect {
                Expect::FaceRows => assert!(entries >= face_rows, "{}: {entries}", case.what),
                // A tile's credit, its pair and at most a few reads: far below a face row a read.
                Expect::Fewer => assert!(4 * entries <= face_rows, "{}: {entries}", case.what),
            }
            for t in src {
                s.free(t).unwrap();
            }
        }
    });
}

#[test]
fn a_hole_keeps_its_claim_and_near_misses_take_the_slow_path() {
    with_session(|s| {
        let cols = 64;
        let host: Vec<Vec<u32>> = (0..2)
            .map(|k| raw_bits(99 + k as u64, SOURCE_ROWS * cols))
            .collect();
        let src: Vec<DramTensor> = host
            .iter()
            .map(|h| s.upload_bits(h, SOURCE_ROWS, cols, Elem::F32).unwrap())
            .collect();
        let sources: Vec<&DramTensor> = src.iter().collect();
        // A repeated whole tile with one hole, ragged (a tensor with no padding is trivially zero):
        // the real rows are the host's, the claim undefined.
        let mut holed: Vec<(usize, usize)> = (0..120).map(|i| (0, i % 32)).collect();
        holed[70] = (GATHER_HOLE, 0);
        let out = s.gather_rows(&sources, &holed, cols).unwrap();
        let got = s.download_bits(&out).unwrap();
        if let Some((_, e)) = mismatch(&got, &host_gather(&host, &holed, cols), cols) {
            panic!("a hole: {e}");
        }
        assert_eq!(out.pad(), Pad::Undefined, "a hole is no zero row");
        s.free(out).unwrap();
        // Near misses: a repeated row with one other row, and a repeated whole tile with one row
        // out of its place. Each is the host's for itself, so it differs from the pattern's
        // output at exactly that row: neither was served from the pattern's staged slot or read
        // as the whole tile.
        let repeated: Vec<(usize, usize)> = vec![(1, 9); 160];
        let tiled: Vec<(usize, usize)> = (0..160).map(|i| (1, 64 + i % 32)).collect();
        for (what, pattern, row, other) in [
            ("one row repeated", &repeated, 101, (1, 10)),
            ("a whole tile repeated", &tiled, 77, (1, 64 + 14)),
        ] {
            let mut near = pattern.clone();
            near[row] = other;
            assert_ne!(near[row], pattern[row]);
            let pattern_out = s.gather_rows(&sources, pattern, cols).unwrap();
            let base = s.download_bits(&pattern_out).unwrap();
            s.free(pattern_out).unwrap();
            let out = s.gather_rows(&sources, &near, cols).unwrap();
            let got = s.download_bits(&out).unwrap();
            if let Some((_, e)) = mismatch(&got, &host_gather(&host, &near, cols), cols) {
                panic!("{what}, a near miss: {e}");
            }
            let pattern_want: Vec<Option<u32>> = base.iter().map(|&b| Some(b)).collect();
            let (at, _) = mismatch(&got, &pattern_want, cols)
                .unwrap_or_else(|| panic!("{what}: the near miss is the pattern's output"));
            assert_eq!(at, row, "{what}: the near miss differs first at row {at}");
            let rest_differs = (row + 1..near.len())
                .any(|r| (0..cols).any(|c| got[r * cols + c] != base[r * cols + c]));
            assert!(!rest_differs, "{what}: rows past the near miss differ");
            s.free(out).unwrap();
        }
        for t in src {
            s.free(t).unwrap();
        }
    });
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    // Negative zeros, infinities and extremes, but no NaN (whose payload a host conversion need
    // not keep) and no subnormal (the transposes of a trailing axis's broadcast are not the row
    // gather's to answer for): the gather's own handling of those is the session cases' above.
    raw_bits(seed, n)
        .into_iter()
        .map(|b| {
            let v = f32::from_bits(b);
            if v.is_nan() || v.is_subnormal() {
                f32::from_bits(b & 0x8000_0000)
            } else {
                v
            }
        })
        .collect()
}

fn bits<B: burn::tensor::backend::Backend, const D: usize>(t: Tensor<B, D>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// `v` of `from` expanded to `to` on `TtBackend` and made a matrix (a swap and its inverse), and
/// whether a broadcast's row gather ran; and on burn-flex.
fn expand_both<const D: usize>(
    d: &TtDevice,
    v: &[f32],
    from: [usize; D],
    to: [usize; D],
) -> (Vec<u32>, Vec<u32>, bool) {
    let x = Tensor::<TtBackend, D>::from_data(TensorData::new(v.to_vec(), from), d);
    let (got, report) = burn_tt::with_report(|| {
        let y = x.expand(to).swap_dims(0, 1).swap_dims(0, 1);
        bits(y)
    });
    let gathered = report.op("broadcast/expand").is_some_and(|s| s.jobs > 0);
    let want = bits(
        Tensor::<Flex, D>::from_data(TensorData::new(v.to_vec(), from), &FlexDevice).expand(to),
    );
    (got, want, gathered)
}

#[test]
fn burn_expands_equal_burn_flex() {
    with_device(Config::default(), |d| {
        let check = |what: &str, (got, want, gathered): (Vec<u32>, Vec<u32>, bool)| {
            assert!(gathered, "{what}: no broadcast's row gather ran");
            assert_eq!(got.len(), want.len(), "{what}");
            if let Some(i) = got.iter().zip(&want).position(|(g, w)| g != w) {
                panic!(
                    "{what}: element {i}: {:#010x}, not {:#010x}",
                    got[i], want[i]
                );
            }
        };
        check("a scalar", expand_both(&d, &values(1, 1), [1, 1], [70, 50]));
        check("a row", expand_both(&d, &values(2, 70), [1, 70], [96, 70]));
        check(
            "a column",
            expand_both(&d, &values(3, 100), [100, 1], [100, 64]),
        );
        check(
            "a block of whole tiles",
            expand_both(&d, &values(4, 32 * 64), [1, 1, 32, 64], [2, 3, 32, 64]),
        );
        check(
            "heads repeated for their groups",
            expand_both(&d, &values(5, 2 * 64 * 32), [2, 1, 64, 32], [2, 3, 64, 32]),
        );
    });
}
