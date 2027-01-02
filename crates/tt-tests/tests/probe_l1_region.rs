//! The movements a persistent hyper-connection region would make, measured before it is built
//! (`l1-dataflow` plan, track 6, Phase 4.0; the design is a session note). The region keeps a
//! 1,024-row chunk's boundary (a block's write, the next block's read) in L1 on `32 x k` units: a
//! unit a tile row and a column block of every stream. Four things decide whether that pays:
//!
//! - **P1, the norm's statistic chained over units.** A row's sum of squares is accumulated by the
//!   `k` units of the row in turn, the unfolded accumulator tile handed on, and folded at the last.
//!   Host-only: the same programs on the specification model (`sfpu::interp`), each unit a fresh
//!   `Dst`, bit for bit `sfpu::norm`'s one-run statistic over specials at `k` 1..=8 (uneven blocks
//!   too), and a chain in the wrong order caught. The card side of the handoff (an unfolded `F32`
//!   accumulator stored, read back into `Dst` and accumulated on) is `step31_reduce`'s
//!   `chunked_reductions_are_the_programs`, which a carried accumulator already passes.
//! - **P2, peer reads (`op::READ_L1`) fanned out.** `down` reads the other units' `xn` tiles from
//!   their L1: 1 MiB a reader. One holder read by 1, 4 and 8 readers at once, in 4 KiB and 16 KiB
//!   reads, and four units of a row each reading the other three (the region's own pattern).
//!   `failed-approaches.md` D5 (B pulled from holders) is the warning: the slope is the result.
//! - **P3, a big multicast.** The weights shared across row tiles: 512 KiB from one unit to a
//!   rectangle of 30 (`op::WRITE_L1_MCAST`, 256 KiB entries), then 4 and 8 senders at once into
//!   four disjoint rectangles (two senders a rectangle at 8).
//! - **P4, a row's handoffs.** Four units of a row: a 16 KiB accumulator handed `c0 -> c1 -> c2 ->
//!   c3` (`WRITE_L1`, then a credit), the last multicasting a 4 KiB statistic back to the other
//!   three and crediting each: a round is three hops and the return. And the same four units' `B`
//!   at a released barrier (`op::BARRIER`).
//!
//! On ttsim every probe checks its bytes land and its credits count (timing there means nothing).
//! On the card (`cargo xtask silicon --release --device 0 --include-ignored --filter
//! probe_l1_region`) each arm is host-timed from the release of every gated list to the last done,
//! the median of `REPS` after a warm-up, the bytes checked after the runs. Kill lines (the
//! design's, before building): P2 above 150 us a reader at 4 readers, or P4 above 15 us a hop.
#![cfg_attr(not(feature = "silicon"), allow(dead_code))]

use std::time::{Duration, Instant};

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::words::Corners;
use tt_isa::dm::{self, op, Mover};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, L1Writes};
use tt_kernels::sfpu::interp::Vector;
use tt_kernels::sfpu::kernel::{A_ROW, OUT_ROW};
use tt_kernels::sfpu::reduce::{accumulate_squares, finish_rows, Axis, ReduceOp};
use tt_kernels::sfpu::{norm, Format, LReg, Program};
use tt_tests::bench::{report, Stats, REPS};
use tt_tests::data::pattern;
use tt_tests::harness::{in_device, tensix_grid, tile, Dev, ON_SILICON};
use tt_tests::mover::start;

// ---------------------------------------------------------------------------------------------
// P1: the statistic chained over units, on the specification model.

/// A tile row `x` (`[32, cols]`, row-major) as tile `j`'s datums.
fn tile_of(x: &[f32], cols: usize, j: usize) -> Vec<u32> {
    let mut t = vec![0u32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            t[dm::face_index(r, c)] = x[r * cols + 32 * j + c].to_bits();
        }
    }
    t
}

/// The continuation's first program (`sfpu::reduce::continuation_roles`): the handed-on
/// accumulator, unpacked at `A_ROW`, copied as raw words to the accumulator's rows.
fn carry_in() -> Vec<tt_isa::isa::Instruction> {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        p.store(LReg::L0, Format::Int32, OUT_ROW + o);
    });
    p.finish()
}

/// Each row's statistic of `x` (`[32, cols]`, whole tiles) with its tiles split over units as
/// `blocks` (tile counts, in the order the chain visits them): each unit a fresh `Dst`, the
/// accumulator's bits handed to the next, the last folding and finishing. `order` visits the
/// blocks in that order (a wrong one is the negative control).
fn chained(x: &[f32], cols: usize, blocks: &[usize], order: &[usize], eps: f32) -> Vec<u32> {
    assert_eq!(blocks.iter().sum::<usize>() * 32, cols);
    let starts: Vec<usize> = blocks
        .iter()
        .scan(0, |s, &b| {
            let at = *s;
            *s += b;
            Some(at)
        })
        .collect();
    let mut carried: Option<Vec<u32>> = None;
    let (_, fin) = norm::math(cols / 32, 32, eps, 32);
    for (n, &b) in order.iter().enumerate() {
        let mut v = Vector::new();
        if let Some(acc) = &carried {
            v.put_tile(A_ROW as usize, acc);
            v.run(&carry_in()).unwrap();
        }
        for j in starts[b]..starts[b] + blocks[b] {
            v.put_tile(A_ROW as usize, &tile_of(x, cols, j));
            let first = carried.is_none() && j == starts[b];
            v.run(&accumulate_squares(first, None, 32)).unwrap();
        }
        if n + 1 == order.len() {
            v.run(&fin).unwrap();
            let t = v.tile(OUT_ROW as usize);
            return (0..32).map(|r| t[dm::face_index(r, 0)]).collect();
        }
        carried = Some(v.tile(OUT_ROW as usize));
    }
    unreachable!()
}

/// A stream's tile row: mixed magnitudes, every special a sum of squares can meet.
fn stream_row(cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut x: Vec<f32> = (0..32 * cols)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let scale = [1.0e-3f32, 1.0, 37.0, 3.0e15][i % 4];
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect();
    let specials = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NAN,
        f32::MAX,
        -f32::MAX,
    ];
    // One special a row, in a column of its own block; two rows left plain.
    for r in 0..30 {
        x[r * cols + (r * 67) % cols] = specials[r % specials.len()];
    }
    x
}

#[test]
fn p1_a_statistic_chained_over_units_is_the_one_runs_bits() {
    let cols = 2048;
    let eps = 1e-6;
    for seed in [1u64, 7, 99] {
        let x = stream_row(cols, seed);
        let whole: Vec<u32> = norm::reference(&x, 32, cols, eps)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        // Every k of the design, the uneven 22/21/21 among them.
        for blocks in [
            vec![64],
            vec![32, 32],
            vec![22, 21, 21],
            vec![16; 4],
            vec![13, 13, 13, 13, 12],
            vec![8; 8],
        ] {
            let order: Vec<usize> = (0..blocks.len()).collect();
            let got = chained(&x, cols, &blocks, &order, eps);
            assert_eq!(
                got, whole,
                "seed {seed}, blocks {blocks:?}: chained bits differ"
            );
        }
    }
    // The negative control: the same blocks visited out of order give other bits on some row.
    let x = stream_row(cols, 5);
    let whole: Vec<u32> = norm::reference(&x, 32, cols, eps)
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let blocks = vec![16; 4];
    assert_ne!(
        chained(&x, cols, &blocks, &[1, 0, 2, 3], eps),
        whole,
        "a chain out of order matched: the check cannot see the order"
    );
}

/// `finish_rows` is the fold `norm::math` ends with: named so a change to either shows here.
#[test]
fn p1_the_fold_is_norms() {
    let (_, fin) = norm::math(64, 32, 1e-6, 32);
    let fold = finish_rows(ReduceOp::Sum, Axis::Cols, 32);
    assert_eq!(&fin[..fold.len()], &fold[..]);
}

// ---------------------------------------------------------------------------------------------
// Device probes: shared pieces.

/// Rows a sample repeats, and samples: few on ttsim, where only the bytes are checked.
fn reps() -> usize {
    if ON_SILICON {
        REPS
    } else {
        1
    }
}

/// The top 64 KiB of the arena on every tile: P4's slots and every probe's words.
const WORDS_LEN: u64 = 64 << 10;
fn words_window() -> std::ops::Range<u64> {
    tt_isa::l1::DATA.end - WORDS_LEN..tt_isa::l1::DATA.end
}
/// Each tile's start word (the gate every list opens with), and P4's two counters.
fn start_word() -> u32 {
    (tt_isa::l1::DATA.end - 96) as u32
}
fn arrived_word() -> u32 {
    (tt_isa::l1::DATA.end - 64) as u32
}
fn released_word() -> u32 {
    (tt_isa::l1::DATA.end - 32) as u32
}

/// Where a source and a landing area sit: 256 KiB each, low in the arena.
const SRC: u32 = 0x2_0000;
const DST: u32 = 0x6_0000;
const AREA: u32 = 256 << 10;

fn gate() -> [u32; 8] {
    [op::WAIT_CREDIT, start_word(), 1, 0, 0, 0, 0, 0]
}

/// Queue each list (its gate first) held, open every gate, and time until all are done.
fn timed(
    d: &mut Dev<'_>,
    w: &Window,
    lists: Vec<(&mut DataMover<Noc0>, Vec<[u32; 8]>)>,
) -> Duration {
    let mut queued = Vec::new();
    for (m, list) in lists {
        let at = m.tile();
        tt_kernels::channel::prepare(d, w, at, &[start_word(), arrived_word(), released_word()])
            .unwrap();
        let mut all = vec![gate()];
        all.extend(list);
        let n = m.enqueue_held(d, w, &all).unwrap();
        queued.push((m, n));
    }
    let began = Instant::now();
    for (m, _) in &queued {
        d.write32(w, m.tile(), u64::from(start_word()), 1).unwrap();
    }
    for (m, n) in queued {
        m.release_held(n);
        m.wait_for(d, w, n).unwrap();
    }
    began.elapsed()
}

fn us(t: Duration) -> f64 {
    t.as_secs_f64() * 1e6
}

fn verdict(what: &str, median: f64, kill: f64) {
    if !ON_SILICON {
        return;
    }
    let call = if median > kill { "KILL" } else { "holds" };
    println!("VERDICT {what}: {median:.2} us against the {kill} us line: {call}");
}

/// The chip's columns 1..=7 and 10..=14: present on every Blackhole with 12 or more columns.
fn twelve_columns(d: &mut Dev<'_>) {
    let grid = tensix_grid(d);
    assert!(
        grid.enabled_column_count() >= 12,
        "the probes place tiles in 12 columns; this chip has {}",
        grid.enabled_column_count()
    );
}

// ---------------------------------------------------------------------------------------------
// P2: peer reads.

const HOLDER: (u8, u8) = (2, 2);
const READERS: [(u8, u8); 8] = [
    (3, 2),
    (4, 2),
    (5, 2),
    (6, 2),
    (3, 3),
    (4, 3),
    (5, 3),
    (6, 3),
];
const ROW: [(u8, u8); 4] = [(3, 6), (4, 6), (5, 6), (6, 6)];
/// What each reader reads a sample (on ttsim a sixteenth: only its bytes are checked there).
fn read_total() -> u32 {
    if ON_SILICON {
        1 << 20
    } else {
        64 << 10
    }
}
/// A holder's source area read: 256 KiB on the card (as the design's 64 tiles of a stream
/// block), a sixteenth on ttsim.
fn area() -> u32 {
    if ON_SILICON {
        AREA
    } else {
        AREA / 16
    }
}

/// `[READ_L1]` entries reading `total` bytes from `holder`'s source area in `len` pieces, cycling
/// through it and through the reader's landing area at the same offsets.
fn reads(holder: (u8, u8), total: u32, len: u32) -> Vec<[u32; 8]> {
    (0..total / len)
        .map(|i| {
            let off = (i * len) % area();
            [
                op::READ_L1,
                u32::from(holder.0),
                u32::from(holder.1),
                SRC + off,
                DST + off,
                len,
                0,
                0,
            ]
        })
        .collect()
}

fn reader(d: &mut Dev<'_>, w: &Window, at: (u8, u8), holders: &[(u8, u8)]) -> DataMover<Noc0> {
    let mut b = start(d, w, at, Mover::B);
    b.set_l1_writes(L1Writes {
        tiles: holders.to_vec(),
        window: u64::from(SRC)..u64::from(SRC + AREA),
        ..Default::default()
    })
    .unwrap();
    b
}

/// `len` bytes at `addr` on `at` set to a byte no source holds whole: L1 outlives processes, so a
/// check after an arm sees only what that arm landed.
fn poison(d: &mut Dev<'_>, w: &Window, at: (u8, u8), addr: u32, len: usize) {
    let t = tile(d, at.0, at.1);
    d.l1_write(w, t, u64::from(addr), &vec![0xA5u8; len])
        .unwrap();
}

fn read_back(d: &mut Dev<'_>, w: &Window, at: (u8, u8), addr: u32, len: usize) -> Vec<u8> {
    let t = tile(d, at.0, at.1);
    let mut v = vec![0u8; len];
    d.l1_read(w, t, u64::from(addr), &mut v).unwrap();
    v
}

#[test]
#[cfg_attr(feature = "silicon", ignore = "probe: run with --include-ignored")]
fn p2_peer_reads_fanned_out() {
    in_device(|d| {
        twelve_columns(d);
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let mut sources = Vec::new();
        for (i, at) in std::iter::once(HOLDER).chain(ROW).enumerate() {
            let t = tile(d, at.0, at.1);
            let src = pattern(AREA as usize, 0x4000 + i as u32);
            d.l1_write(&w, t, u64::from(SRC), &src).unwrap();
            sources.push(src);
        }
        let mut fan: Vec<DataMover<Noc0>> = READERS
            .iter()
            .map(|&r| reader(d, &w, r, &[HOLDER]))
            .collect();
        for len in [4096u32, 16384] {
            for n in [1usize, 4, 8] {
                for &r in &READERS[..n] {
                    poison(d, &w, r, DST, area() as usize);
                }
                let mut samples = Vec::new();
                for rep in 0..=reps() {
                    let lists = fan[..n]
                        .iter_mut()
                        .map(|m| (m, reads(HOLDER, read_total(), len)))
                        .collect();
                    let t = timed(d, &w, lists);
                    if rep > 0 || !ON_SILICON {
                        samples.push(us(t));
                    }
                }
                for &r in &READERS[..n] {
                    let got = read_back(d, &w, r, DST, area() as usize);
                    assert!(
                        got == sources[0][..area() as usize],
                        "reader {r:?} ({n} readers, {len} B reads) landed other bytes"
                    );
                }
                let stats = Stats::of(samples);
                report(
                    &format!("probe_l1_region_p2_fanout_{n}_readers_{}k", len / 1024),
                    "us",
                    "host, release to every reader's 1 MiB done",
                    stats,
                );
                if n == 4 {
                    verdict(
                        &format!("P2 4 readers of one holder, {} KiB reads", len / 1024),
                        stats.median,
                        150.0,
                    );
                }
            }
        }
        for m in fan {
            m.stop(d, &w).unwrap();
        }
        // The region's own pattern: each of a row's four units reads the other three's 256 KiB,
        // a holder after another (K ascending), in 4 KiB reads.
        let mut row: Vec<DataMover<Noc0>> = ROW
            .iter()
            .map(|&u| {
                let others: Vec<_> = ROW.iter().copied().filter(|&o| o != u).collect();
                reader(d, &w, u, &others)
            })
            .collect();
        for &u in &ROW {
            poison(d, &w, u, DST, area() as usize);
        }
        let mut samples = Vec::new();
        for rep in 0..=reps() {
            let lists = row
                .iter_mut()
                .zip(ROW)
                .map(|(m, u)| {
                    let list: Vec<[u32; 8]> = ROW
                        .iter()
                        .filter(|&&o| o != u)
                        .flat_map(|&o| reads(o, area(), 4096))
                        .collect();
                    (m, list)
                })
                .collect();
            let t = timed(d, &w, lists);
            if rep > 0 || !ON_SILICON {
                samples.push(us(t));
            }
        }
        for (i, &u) in ROW.iter().enumerate() {
            // The last holder each read is the last other unit of the row.
            let last = (0..4).rev().find(|&o| o != i).unwrap();
            let got = read_back(d, &w, u, DST, area() as usize);
            assert!(
                got == sources[1 + last][..area() as usize],
                "row unit {u:?} landed other bytes"
            );
        }
        let stats = Stats::of(samples);
        report(
            "probe_l1_region_p2_row_of_4_each_reads_3",
            "us",
            "host, release to every unit's 768 KiB done",
            stats,
        );
        verdict(
            "P2 a row of 4, each reading the other 3 (768 KiB)",
            stats.median,
            150.0,
        );
        for m in row {
            m.stop(d, &w).unwrap();
        }
    });
}

/// P2b's groups of four: a row, a column and a 2x2 square, each unit holding its own 256 KiB.
const GROUPS: [(&str, [(u8, u8); 4]); 3] = [
    ("row", [(3, 6), (4, 6), (5, 6), (6, 6)]),
    ("column", [(2, 6), (2, 7), (2, 8), (2, 9)]),
    ("square", [(4, 8), (5, 8), (4, 9), (5, 9)]),
];

/// P2's row of four again, after the card (run `1797907137`) put it at 186 us in 4 KiB reads:
/// each of a group's four units reads the other three's 256 KiB, laid out as a row, a column and
/// a 2x2 square (are the row's shared links the cost?), in 4 KiB and 16 KiB reads (16 KiB is a
/// read's most, `MAX_REQUEST_BYTES`), with the holders in the same order on every unit (all start
/// on the same holder) or staggered (unit `u` reads `u + 1`, `u + 2`, `u + 3`).
#[test]
#[cfg_attr(feature = "silicon", ignore = "probe: run with --include-ignored")]
fn p2b_groups_of_four_each_reading_the_other_three() {
    in_device(|d| {
        twelve_columns(d);
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        for (name, group) in GROUPS {
            let mut sources = Vec::new();
            for (i, at) in group.iter().enumerate() {
                let t = tile(d, at.0, at.1);
                let src = pattern(AREA as usize, 0x5000 + 16 * i as u32 + name.len() as u32);
                d.l1_write(&w, t, u64::from(SRC), &src).unwrap();
                sources.push(src);
            }
            let mut movers: Vec<DataMover<Noc0>> = group
                .iter()
                .map(|&u| {
                    let others: Vec<_> = group.iter().copied().filter(|&o| o != u).collect();
                    reader(d, &w, u, &others)
                })
                .collect();
            for len in [4096u32, 16384] {
                for staggered in [false, true] {
                    // Unit `i`'s holders, in the order it reads them.
                    let order = |i: usize| -> Vec<usize> {
                        match staggered {
                            true => (1..4).map(|k| (i + k) % 4).collect(),
                            false => (0..4).filter(|&o| o != i).collect(),
                        }
                    };
                    for &u in &group {
                        poison(d, &w, u, DST, area() as usize);
                    }
                    let mut samples = Vec::new();
                    for rep in 0..=reps() {
                        let lists = movers
                            .iter_mut()
                            .enumerate()
                            .map(|(i, m)| {
                                let list: Vec<[u32; 8]> = order(i)
                                    .into_iter()
                                    .flat_map(|o| reads(group[o], area(), len))
                                    .collect();
                                (m, list)
                            })
                            .collect();
                        let t = timed(d, &w, lists);
                        if rep > 0 || !ON_SILICON {
                            samples.push(us(t));
                        }
                    }
                    for (i, &u) in group.iter().enumerate() {
                        let last = *order(i).last().unwrap();
                        let got = read_back(d, &w, u, DST, area() as usize);
                        assert!(
                            got == sources[last][..area() as usize],
                            "{name} unit {u:?} ({len} B reads) landed other bytes"
                        );
                    }
                    let how = if staggered { "staggered" } else { "same_order" };
                    let key = format!(
                        "probe_l1_region_p2b_{name}_of_4_each_reads_3_{}k_{how}",
                        len / 1024
                    );
                    let stats = Stats::of(samples);
                    report(
                        &key,
                        "us",
                        "host, release to every unit's 768 KiB done",
                        stats,
                    );
                    verdict(
                        &format!("P2b a {name} of 4, {} KiB reads, {how}", len / 1024),
                        stats.median,
                        150.0,
                    );
                }
            }
            for m in movers {
                m.stop(d, &w).unwrap();
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// P3: big multicasts.

/// Four rectangles of the grid's left and right halves, none across the non-memory column.
const RECTS: [((u8, u8), (u8, u8)); 4] = [
    ((1, 2), (3, 11)),
    ((4, 2), (6, 11)),
    ((10, 2), (12, 11)),
    ((13, 2), (14, 11)),
];
/// The senders: column 7, outside every rectangle.
const SENDERS: [(u8, u8); 8] = [
    (7, 2),
    (7, 3),
    (7, 4),
    (7, 5),
    (7, 6),
    (7, 7),
    (7, 8),
    (7, 9),
];
/// A recipient's window: two 256 KiB halves (one entry's most), one a sender of its rectangle.
/// On ttsim a sixteenth, as P2's.
fn mcast_len() -> u32 {
    if ON_SILICON {
        dm::MCAST_LEN_MAX
    } else {
        dm::MCAST_LEN_MAX / 16
    }
}
fn mcast_window() -> std::ops::Range<u64> {
    let top = tt_isa::l1::DATA.end - WORDS_LEN;
    top - 2 * u64::from(dm::MCAST_LEN_MAX)..top
}
/// Each sender sends its 256 KiB this many times a sample: 512 KiB.
const MCAST_ROUNDS: u32 = 2;

fn rect_tiles(r: ((u8, u8), (u8, u8))) -> Vec<(u8, u8)> {
    let ((x0, y0), (x1, y1)) = r;
    (y0..=y1)
        .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
        .collect()
}

#[test]
#[cfg_attr(feature = "silicon", ignore = "probe: run with --include-ignored")]
fn p3_big_multicasts() {
    in_device(|d| {
        twelve_columns(d);
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        for r in RECTS {
            for (x, y) in rect_tiles(r) {
                tile(d, x, y);
            }
        }
        // Sender `s` serves rectangle `s % 4`, into half `s / 4` of its window.
        let mut senders = Vec::new();
        let mut sources = Vec::new();
        for (s, &at) in SENDERS.iter().enumerate() {
            let mut nc = start(d, &w, at, Mover::NC);
            nc.set_l1_writes(L1Writes {
                tiles: rect_tiles(RECTS[s % 4]),
                window: mcast_window(),
                ..Default::default()
            })
            .unwrap();
            nc.set_write_noc(d, &w, Niu::Noc1).unwrap();
            let src = pattern(mcast_len() as usize, 0x7000 + s as u32);
            d.l1_write(&w, nc.tile(), u64::from(SRC), &src).unwrap();
            senders.push(nc);
            sources.push(src);
        }
        let list = |s: usize| -> Vec<[u32; 8]> {
            let (a, b) = RECTS[s % 4];
            let to = mcast_window().start as u32 + (s / 4) as u32 * dm::MCAST_LEN_MAX;
            (0..MCAST_ROUNDS)
                .map(|_| {
                    [
                        op::WRITE_L1_MCAST,
                        Corners { start: a, end: b }.bits(),
                        0,
                        to,
                        SRC,
                        mcast_len(),
                        0,
                        0,
                    ]
                })
                .collect()
        };
        for n in [1usize, 4, 8] {
            for s in 0..n {
                let to = mcast_window().start as u32 + (s / 4) as u32 * dm::MCAST_LEN_MAX;
                for at in rect_tiles(RECTS[s % 4]) {
                    poison(d, &w, at, to, mcast_len() as usize);
                }
            }
            let mut samples = Vec::new();
            for rep in 0..=reps() {
                let lists = senders[..n]
                    .iter_mut()
                    .enumerate()
                    .map(|(s, m)| (m, list(s)))
                    .collect();
                let t = timed(d, &w, lists);
                if rep > 0 || !ON_SILICON {
                    samples.push(us(t));
                }
            }
            for s in 0..n {
                let to = mcast_window().start as u32 + (s / 4) as u32 * dm::MCAST_LEN_MAX;
                let tiles = rect_tiles(RECTS[s % 4]);
                // Two corners and a middle tile of the rectangle.
                for &at in &[tiles[0], tiles[tiles.len() / 2], tiles[tiles.len() - 1]] {
                    let got = read_back(d, &w, at, to, mcast_len() as usize);
                    assert!(
                        got == sources[s],
                        "sender {s}'s bytes did not land on {at:?} ({n} senders)"
                    );
                }
            }
            report(
                &format!("probe_l1_region_p3_{n}_senders_512k_each"),
                "us",
                "host, release to every sender's 512 KiB multicast done",
                Stats::of(samples),
            );
        }
        for m in senders {
            m.stop(d, &w).unwrap();
        }
    });
}

/// A corner and the one opposite it.
type Span = ((u8, u8), (u8, u8));
/// A sender's tile, and the rectangle it sends to.
type Sender = ((u8, u8), Span);

/// One sender's rate by where it stands and how many it sends to, then several at once whose trees
/// share no router: P3's senders cross each other's.
#[test]
#[cfg_attr(feature = "silicon", ignore = "probe: run with --include-ignored")]
fn p3b_multicasts_from_beside_their_rectangles() {
    const ROUNDS: u32 = if ON_SILICON { 16 } else { 1 };
    let whole: Span = ((1, 2), (4, 9));
    let four: [Sender; 4] = [
        ((4, 10), whole),
        ((7, 10), ((5, 2), (7, 9))),
        ((12, 10), ((10, 2), (12, 9))),
        ((14, 10), ((13, 2), (14, 9))),
    ];
    let cases: [(&str, Vec<Sender>); 9] = [
        ("one tile", vec![((4, 10), ((4, 9), (4, 9)))]),
        ("two tiles of a column", vec![((4, 10), ((4, 8), (4, 9)))]),
        ("a column of 8", vec![((4, 10), ((4, 2), (4, 9)))]),
        ("a row of 4", vec![((4, 10), ((1, 9), (4, 9)))]),
        ("4 x 8 from above", vec![((4, 10), whole)]),
        ("4 x 8 from beside", vec![((5, 9), whole)]),
        ("4 x 8 from its corner", vec![((4, 9), whole)]),
        ("two of four", four[..2].to_vec()),
        ("four of four", four.to_vec()),
    ];
    in_device(|d| {
        twelve_columns(d);
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let to = mcast_window().start as u32;
        for (name, senders) in cases {
            let mut movers = Vec::new();
            for &(at, rect) in &senders {
                for (x, y) in rect_tiles(rect) {
                    tile(d, x, y);
                }
                let mut nc = start(d, &w, at, Mover::NC);
                nc.set_l1_writes(L1Writes {
                    tiles: rect_tiles(rect),
                    window: mcast_window(),
                    ..Default::default()
                })
                .unwrap();
                nc.set_write_noc(d, &w, Niu::Noc1).unwrap();
                movers.push(nc);
            }
            for len in [mcast_len(), mcast_len() / 2, mcast_len() / 16] {
                let entries = ROUNDS * (mcast_len() / len);
                let sent: Vec<Vec<u8>> = (0..senders.len())
                    .map(|s| pattern(len as usize, 0x7100 + s as u32))
                    .collect();
                for (nc, src) in movers.iter().zip(&sent) {
                    d.l1_write(&w, nc.tile(), u64::from(SRC), src).unwrap();
                }
                let mut samples = Vec::new();
                for rep in 0..=reps() {
                    let lists = movers.iter_mut().zip(&senders).map(|(m, &(_, rect))| {
                        let (start, end) = rect;
                        let corners = Corners { start, end }.bits();
                        let entry = [op::WRITE_L1_MCAST, corners, 0, to, SRC, len, 0, 0];
                        (m, vec![entry; entries as usize])
                    });
                    let t = timed(d, &w, lists.collect());
                    if rep > 0 || !ON_SILICON {
                        samples.push(us(t));
                    }
                }
                for (&(at, rect), src) in senders.iter().zip(&sent) {
                    for tile in rect_tiles(rect).into_iter().filter(|&t| t != at) {
                        assert!(
                            read_back(d, &w, tile, to, len as usize) == *src,
                            "{name}: {tile:?}"
                        );
                    }
                }
                let median = Stats::of(samples).median;
                let bytes = f64::from(len) * f64::from(entries);
                println!(
                    "MEASURE multicast {name}, {len} bytes an entry: {median:.1} us, {:.1} GB/s a sender",
                    bytes / median / 1e3
                );
            }
            for m in movers {
                m.stop(d, &w).unwrap();
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// P4: a row's handoffs.

const CHAIN: [(u8, u8); 4] = [(3, 9), (4, 9), (5, 9), (6, 9)];
/// The accumulator a hop hands on, and the statistic the last unit returns.
const HOP_LEN: u32 = 16 << 10;
const STAT_LEN: u32 = 4096;
fn in_slot() -> u32 {
    words_window().start as u32
}
fn stat_slot() -> u32 {
    in_slot() + HOP_LEN
}
/// Rounds a sample: five entries a round on the last unit, inside one list.
fn rounds() -> u32 {
    if ON_SILICON {
        64
    } else {
        3
    }
}

/// The four NC lists of `rounds` rounds.
fn chain_lists(rounds: u32) -> [Vec<[u32; 8]>; 4] {
    let c = CHAIN;
    let hop = |to: (u8, u8), from: u32| -> [[u32; 8]; 2] {
        [
            [
                op::WRITE_L1,
                u32::from(to.0),
                u32::from(to.1),
                in_slot(),
                from,
                HOP_LEN,
                0,
                0,
            ],
            [
                op::CREDIT,
                u32::from(to.0),
                u32::from(to.1),
                arrived_word(),
                1,
                0,
                0,
                0,
            ],
        ]
    };
    let mut lists: [Vec<[u32; 8]>; 4] = Default::default();
    for i in 1..=rounds {
        if i > 1 {
            lists[0].push([op::WAIT_CREDIT, released_word(), i - 1, 0, 0, 0, 0, 0]);
        }
        lists[0].extend(hop(c[1], SRC));
        for u in 1..3 {
            lists[u].push([op::WAIT_CREDIT, arrived_word(), i, 0, 0, 0, 0, 0]);
            lists[u].extend(hop(c[u + 1], in_slot()));
        }
        lists[3].push([op::WAIT_CREDIT, arrived_word(), i, 0, 0, 0, 0, 0]);
        lists[3].push([
            op::WRITE_L1_MCAST,
            Corners {
                start: c[0],
                end: c[2],
            }
            .bits(),
            0,
            stat_slot(),
            in_slot(),
            STAT_LEN,
            0,
            0,
        ]);
        for &to in &c[..3] {
            lists[3].push([
                op::CREDIT,
                u32::from(to.0),
                u32::from(to.1),
                released_word(),
                1,
                0,
                0,
                0,
            ]);
        }
    }
    lists
}

#[test]
#[cfg_attr(feature = "silicon", ignore = "probe: run with --include-ignored")]
fn p4_a_rows_handoffs() {
    in_device(|d| {
        twelve_columns(d);
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let mut ncs: Vec<DataMover<Noc0>> = CHAIN
            .iter()
            .map(|&at| {
                let mut nc = start(d, &w, at, Mover::NC);
                nc.set_l1_writes(L1Writes {
                    tiles: CHAIN.to_vec(),
                    window: words_window(),
                    ..Default::default()
                })
                .unwrap();
                nc.set_write_noc(d, &w, Niu::Noc1).unwrap();
                nc
            })
            .collect();
        let src = pattern(HOP_LEN as usize, 0x9100);
        let t0 = tile(d, CHAIN[0].0, CHAIN[0].1);
        d.l1_write(&w, t0, u64::from(SRC), &src).unwrap();
        for &u in &CHAIN {
            poison(d, &w, u, in_slot(), (HOP_LEN + STAT_LEN) as usize);
        }
        let n = rounds();
        let mut samples = Vec::new();
        for rep in 0..=reps() {
            let lists = chain_lists(n);
            let lists = ncs.iter_mut().zip(lists).collect();
            let t = timed(d, &w, lists);
            if rep > 0 || !ON_SILICON {
                samples.push(us(t) / f64::from(n));
            }
        }
        let got = read_back(d, &w, CHAIN[3], in_slot(), HOP_LEN as usize);
        assert!(
            got == src,
            "the accumulator did not reach the row's last unit whole"
        );
        for &u in &CHAIN[..3] {
            let got = read_back(d, &w, u, stat_slot(), STAT_LEN as usize);
            assert!(
                got == src[..STAT_LEN as usize],
                "the statistic did not return to {u:?}"
            );
        }
        let round = Stats::of(samples);
        report(
            "probe_l1_region_p4_round_3_hops_16k_and_return",
            "us",
            "host, a round's share of the release to the last done",
            round,
        );
        // Three hops and the return: four handoffs a round.
        verdict("P4 a hop (a round / 4)", round.median / 4.0, 15.0);
        for m in ncs {
            m.stop(d, &w).unwrap();
        }

        // The same four units' B at a released barrier, the first unit coordinating.
        let mut bs: Vec<DataMover<Noc0>> =
            CHAIN.iter().map(|&at| start(d, &w, at, Mover::B)).collect();
        let leader = tile(d, CHAIN[0].0, CHAIN[0].1);
        let rect = tt_isa::noc::multicast::corners_hi(CHAIN[1], CHAIN[3], Niu::Noc0);
        let barriers = if ON_SILICON { 100 } else { 3 };
        let mut samples = Vec::new();
        for rep in 0..=reps() {
            d.write32(&w, leader, dm::BARRIER_COUNTER, 0).unwrap();
            d.write32(&w, leader, dm::BARRIER_RECTS, 1).unwrap();
            d.write32(&w, leader, dm::BARRIER_RECTS + 4, rect).unwrap();
            d.write32(&w, leader, dm::BARRIER_RECTS + 8, 3).unwrap();
            for &at in &CHAIN {
                let t = tile(d, at.0, at.1);
                d.write32(&w, t, dm::BARRIER_RELEASE, 0).unwrap();
            }
            let list: Vec<[u32; 8]> = (1..=barriers)
                .map(|i| {
                    [
                        op::BARRIER,
                        4 * i,
                        u32::from(CHAIN[0].0),
                        u32::from(CHAIN[0].1),
                        0,
                        0,
                        1,
                        0,
                    ]
                })
                .collect();
            let lists = bs.iter_mut().map(|m| (m, list.clone())).collect();
            let t = timed(d, &w, lists);
            if rep > 0 || !ON_SILICON {
                samples.push(us(t) / f64::from(barriers));
            }
        }
        report(
            "probe_l1_region_p4_barrier_4_units_released",
            "us",
            "host, a barrier's share of the release to the last done",
            Stats::of(samples),
        );
        for m in bs {
            m.stop(d, &w).unwrap();
        }
    });
}
