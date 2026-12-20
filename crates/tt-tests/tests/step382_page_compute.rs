//! What one expert page computes for on a unit (`docs/plans/operand-reuse.md` §4.2): `gate`, `up`
//! and `down` over one tile row at Inkling 2 Mini's shapes (hidden 2304, `ff` 1152) against BFP8
//! experts, an F32 result. 2,048-row chunks are bound by traffic below [`LINE_MS`] a page and by
//! compute above it. Four arms ([`ARMS`]): an F32 `A` at HiFi4, what the model's products run at
//! (`TtConfig`'s default; neither contract changes it), and at HiFi2; a BF16 `A` at each, R6's
//! candidates (nothing in the model runs them yet).
//!
//! One unit, its pages one after another, each time a replayed trace of nine pages less one of one
//! page, over eight, so a replay's start and the op's ends drop out. Three forms:
//! - **compute**: no gather at all (`tensor::probe_skip_block_gathers`), the operands whatever the
//!   slots hold. This is the number the line is for. Packing and the results' writes stay in it.
//! - **skipped**: a page that holds no tokens, as R1 runs it: the same and its id's read a job.
//! - **read**: the whole page, the only unit reading.
//!
//! What is checked: the read form is the exact integer product in every arm, and over an `A` of
//! eight significant bits it is the one its fidelity makes: exact at HiFi4, and at HiFi2 exactly
//! the product of `A` cut to seven (so an arm at the wrong fidelity fails); the host's count of the compute
//! form's jobs reads **nothing**, and of a skipped page's only id tiles, where the same count of
//! the read form finds each operand once a page (the control: a count that could not see a read
//! would pass the first two); and no form runs faster than its `MVMUL`s alone take.
//!
//! # Many units reading at once (`pages_read_at_once`, R1b)
//!
//! A page each of different experts on 1, 64 and 120 units, over the 65-block weight one of two
//! cards holds, read in each way of [`READS`]. One unit gives the unit's limit, 120 the card's, and
//! 64 is what R1 leaves a 128-row chunk. Each time is a trace of [`ROUNDS`] pages a unit less one of
//! one, over the rounds between. `gate` and `up` are stored as the model stores them, a tile a channel
//! (their columns are no multiple of 8), and laid by column for the arms that read by column; `down`
//! is by column already. In every arm the timed trace's own result is the exact integer
//! product of each page's expert, and is **not** the product of the ids moved by one expert (the
//! control); each arm is the schedule it names (`Session::pipelined_blocks`).
//!
//! # At Qwen4's shapes (`qwen4_pages_read_at_once`)
//!
//! Qwen4's blocks are 16 columns, two a channel, and its weights are by column: job `j` of every page
//! reads the same two channels, whichever expert it is. Inkling's 36-column blocks do not, so the
//! times above need not hold. The ways of [`QWEN4_READS`], at 1, 8, 64 and 120 units, over the
//! 129-block weights one of two cards holds, page `p` on unit `p` with ascending experts, as a
//! route table deals them. Three lines, set before the run, are judged only if `gate` whole (160
//! pages, every one read, as before R1) takes what the model's profile says within 10%.
//!
//! `cargo xtask silicon --release --device 0 --filter step382_page_compute`

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::profile_mode::OpBytes;
use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{
    probe_skip_block_gathers, DramTensor, Elem, GroupedReads, Layout, Pad, Routed,
};
use tt_tests::backend::{with_session, Sess};
use tt_tests::bench::{replay_us, report, Stats};
use tt_tests::grouped::{bfp8_slot, values, weight, Shape};

const HIDDEN: usize = 2304;
const FF: usize = 1152;
/// Pages of the longer trace; the shorter has one.
const PAGES: usize = 9;
/// Warm replays, then timed ones; off the card (`--ignored`, by hand) one, whose time means nothing.
const REPLAYS: [usize; 2] = if cfg!(feature = "silicon") {
    [2, 9]
} else {
    [0, 1]
};
/// A page's compute where a 2,048-row chunk's busiest unit takes as long as its traffic
/// (`docs/plans/operand-reuse.md` §4.2).
const LINE_MS: f64 = 0.45;
/// The card's clock under load, in GHz (`bench::Conditions`): the fastest a floor may assume.
const GHZ: f64 = 1.35;
/// `A`'s format, the fidelity and its phases.
const ARMS: [(TileFormat, Fidelity, u32); 4] = [
    (TileFormat::FP32, Fidelity::HiFi4, 4),
    (TileFormat::FP32, Fidelity::HiFi2, 2),
    (TileFormat::BF16, Fidelity::HiFi4, 4),
    (TileFormat::BF16, Fidelity::HiFi2, 2),
];

#[derive(Copy, Clone, Debug, PartialEq)]
enum Form {
    Read,
    Skipped,
    Compute,
}

/// A product's operands: one page of `A` and [`PAGES`] of them, one expert and the zero block.
struct Operands {
    shape: Shape,
    /// `A`'s format.
    format: TileFormat,
    one: DramTensor,
    all: DramTensor,
    b: DramTensor,
}

impl Operands {
    fn a(&self, pages: usize) -> &DramTensor {
        match pages {
            1 => &self.one,
            PAGES => &self.all,
            _ => unreachable!("no operand of {pages} pages"),
        }
    }
}

fn name(format: TileFormat) -> &'static str {
    match format {
        TileFormat::FP32 => "F32",
        TileFormat::BF16 => "BF16",
        _ => unreachable!("no arm of {format:?}"),
    }
}

/// `v`, every value one BF16 holds, resident as an activation in `format`.
fn activation(s: &mut Sess<'_>, format: TileFormat, v: &[f32], cols: usize) -> DramTensor {
    let rows = v.len() / cols;
    if format == TileFormat::FP32 {
        return s.upload(v, rows, cols).unwrap();
    }
    assert_eq!(format, TileFormat::BF16);
    assert!(v.iter().all(|x| x.to_bits() & 0xffff == 0), "BF16 holds it");
    let bits: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    DramTensor::from_bf16(s.upload_bf16(&bits, rows, cols).unwrap(), Pad::Zero)
}

/// Whether a read form's product `got` is, at every sampled element, the exact sum over `a` and the
/// expert's block of `b` (block 0: its first `K` rows and `N` columns).
fn is_exactly(got: &[f32], shape: Shape, a: &[f32], b: &[f32]) -> bool {
    let (k, n, bc) = (shape.a_cols(), shape.out_cols(), shape.b_dims()[1]);
    let rows = a.len() / k;
    assert_eq!(got.len(), rows * n);
    (0..rows).step_by(7).all(|i| {
        (0..n).step_by(37).chain([n - 1]).all(|j| {
            let exact: f32 = (0..k).map(|q| a[i * k + q] * b[q * bc + j]).sum();
            got[i * n + j] == exact
        })
    })
}

fn run<R>(form: Form, f: impl FnOnce() -> R) -> R {
    probe_skip_block_gathers(form == Form::Compute);
    let r = f();
    probe_skip_block_gathers(false);
    r
}

/// The first `pages` pages' ids (every one the expert, or none but the last) and the skip.
fn ids(form: Form, pages: usize) -> (Vec<u32>, Option<usize>) {
    match form {
        Form::Read | Form::Compute => (vec![0; pages], None),
        Form::Skipped => (vec![1; pages], Some(1)),
    }
}

fn product(
    s: &mut Sess<'_>,
    (shape, a, b): (Shape, &DramTensor, &DramTensor),
    pid: &DramTensor,
    f: Fidelity,
    form: Form,
) -> DramTensor {
    let skip = ids(form, 1).1;
    run(form, || {
        s.matmul_grouped_skipping(a, b, pid, shape.block, shape.mode, f, Elem::F32, skip)
            .unwrap()
    })
}

/// The median replay of `pages` pages, in us.
fn replay(s: &mut Sess<'_>, o: &Operands, f: Fidelity, form: Form, pages: usize) -> f64 {
    let pid = s
        .upload_bits(&ids(form, pages).0, pages, 1, Elem::I32)
        .unwrap();
    s.begin_trace().unwrap();
    let out = product(s, (o.shape, o.a(pages), &o.b), &pid, f, form);
    let id = s.end_trace().unwrap();
    let us = replay_us(s, id, REPLAYS[0], REPLAYS[1]);
    s.release_trace(id).unwrap();
    s.free(out).unwrap();
    s.free(pid).unwrap();
    us
}

/// What `pages` pages read, counted on the host with their real ids.
fn bytes(s: &mut Sess<'_>, o: &Operands, f: Fidelity, form: Form, pages: usize) -> OpBytes {
    let (pid, skip) = ids(form, pages);
    let held = s.upload_bits(&pid, pages, 1, Elem::I32).unwrap();
    let a = o.a(pages);
    let units = run(form, || {
        s.matmul_grouped_bytes(a, &o.b, &held, o.shape.block, o.shape.mode, f, skip, &pid)
            .unwrap()
    });
    s.free(held).unwrap();
    assert_eq!(units.len(), 1, "one unit");
    units[0]
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing, silicon tier: cargo xtask silicon --release --device 0 --filter step382_page_compute"
)]
fn a_page_computes_for() {
    with_session(TileChoice::Count(1), |s| {
        s.set_batching(true).unwrap();
        let mut operands = Vec::new();
        for mode in [Routed::Columns, Routed::Rows] {
            let shape = Shape {
                mode,
                experts: 1,
                block: FF / 32,
                other: HIDDEN,
            };
            // Small integers: exact in BFP8 and BF16, at every fidelity and in every partial sum.
            let whole = |seed, n| -> Vec<f32> {
                values(seed, n).iter().map(|x| (2.0 * x).round()).collect()
            };
            let k = shape.a_cols();
            let [br, bc] = shape.b_dims();
            let (av, bv) = (whole(41, PAGES * 32 * k), whole(43, br * bc));
            // Odd integers of eight significant bits, +-129 to +-255: BF16 holds them, and HiFi2's
            // phases take seven, so it multiplies the even integer below each (towards zero).
            let wide: Vec<f32> = values(47, 32 * k)
                .iter()
                .map(|x| (129.0 + 2.0 * (63.0 * x.abs()).round()).copysign(*x))
                .collect();
            let cut: Vec<f32> = wide.iter().map(|x| x - x.signum()).collect();
            for format in [TileFormat::FP32, TileFormat::BF16] {
                let o = Operands {
                    shape,
                    format,
                    one: activation(s, format, &av[..32 * k], k),
                    all: activation(s, format, &av, k),
                    b: weight(s, &bv, [br, bc]),
                };
                let aw = activation(s, format, &wide, k);
                for (_, f, phases) in ARMS.into_iter().filter(|a| a.0 == format) {
                    let mut read = |a: &DramTensor| {
                        let pages = a.rows / 32;
                        let pid = s.upload_bits(&vec![0; pages], pages, 1, Elem::I32).unwrap();
                        let c = product(s, (shape, a, &o.b), &pid, f, Form::Read);
                        let got = s.download(&c).unwrap();
                        s.free(c).unwrap();
                        s.free(pid).unwrap();
                        got
                    };
                    let what = format!("{mode:?}, {} A, {f:?}", name(format));
                    assert!(is_exactly(&read(&o.all), shape, &av, &bv), "{what}: exact");
                    let got = read(&aw);
                    let (taken, not) = match phases {
                        4 => (&wide, &cut),
                        _ => (&cut, &wide),
                    };
                    assert!(
                        is_exactly(&got, shape, taken, &bv),
                        "{what}: its phases' bits"
                    );
                    assert!(!is_exactly(&got, shape, not, &bv), "{what}: no other's");
                    println!("MEASURE page {what}: the product checked exactly");
                }
                s.free(aw).unwrap();
                operands.push(o);
            }
        }

        let more = (PAGES - 1) as u64;
        // The ids' tile.
        let tile = TileFormat::FP32.slot_bytes();
        let mut computes = Vec::new();
        for (format, f, phases) in ARMS {
            let arm = format!("{} A {f:?}", name(format));
            let mut page_ms = [0.0; 3];
            for (i, form) in [Form::Read, Form::Skipped, Form::Compute]
                .into_iter()
                .enumerate()
            {
                for o in operands.iter().filter(|o| o.format == format) {
                    let (one, all) = (bytes(s, o, f, form, 1), bytes(s, o, f, form, PAGES));
                    let block = o.shape.block_tiles() * bfp8_slot();
                    let row = (o.shape.a_cols() / 32) as u64 * format.slot_bytes();
                    let extra = [all.a - one.a, all.b - one.b, all.read - one.read];
                    match form {
                        Form::Read => assert_eq!(extra[..2], [more * row, more * block]),
                        Form::Skipped => {
                            assert_eq!(extra[..2], [0, 0], "a skipped page reads no operand");
                            assert!(extra[2] > 0 && extra[2] % tile == 0, "its id's tile");
                        }
                        Form::Compute => {
                            assert_eq!([all.a, all.b, all.read, all.reads], [0; 4], "reads nothing")
                        }
                    }
                    // `up` is `gate` again.
                    let times = if o.shape.mode == Routed::Columns {
                        2.0
                    } else {
                        1.0
                    };
                    let us = replay(s, o, f, form, PAGES) - replay(s, o, f, form, 1);
                    let ms = us / more as f64 / 1e3;
                    // 16 `MVMUL`s a tile pair a phase, one a cycle.
                    let pairs = o.shape.block_tiles() as f64;
                    let floor = pairs * 16.0 * phases as f64 / GHZ / 1e6;
                    println!(
                        "MEASURE page {form:?} {arm} {:?}: {ms:.3} ms a page, {:.1} ns a tile \
                         pair (the MVMULs alone {floor:.3} ms); a page reads A {} B {} other {} \
                         bytes",
                        o.shape.mode,
                        ms * 1e6 / pairs,
                        extra[0] / more,
                        extra[1] / more,
                        (extra[2] - extra[0] - extra[1]) / more,
                    );
                    assert!(ms >= floor, "{form:?} {arm}: faster than its MVMULs");
                    page_ms[i] += times * ms;
                }
            }
            let [read, skipped, compute] = page_ms;
            println!(
                "MEASURE page {arm}, gate + up + down on one unit: compute {compute:.3} ms, as R1 \
                 skips it {skipped:.3}, read alone on the card {read:.3}"
            );
            for (form, ms) in [("compute", compute), ("skipped", skipped), ("read", read)] {
                report(
                    &format!("expert page {form} {arm}"),
                    "ms",
                    "host",
                    Stats::of([ms]),
                );
            }
            assert!(read > compute, "{arm}: the reads cost something");
            computes.push((arm, compute));
        }
        // Off the card the times mean nothing, so nothing is concluded from them.
        if cfg!(feature = "silicon") {
            let against: Vec<String> = computes
                .iter()
                .map(|(arm, ms)| {
                    let binds = if *ms < LINE_MS { "traffic" } else { "compute" };
                    format!("{arm} {ms:.3} ({binds})")
                })
                .collect();
            println!(
                "MEASURE page line: compute ms a page against {LINE_MS}, and what binds 2,048-row \
                 chunks: {}",
                against.join(", ")
            );
        }
        for o in operands {
            for t in [o.one, o.all, o.b] {
                s.free(t).unwrap();
            }
        }
    });
}

/// How the units read their pages ([`pages_read_at_once`]), and ms a page predicted at 1, 64 and 120
/// units (`docs/plans/operand-reuse.md` R1b).
const READS: [(&str, GroupedReads, [f64; 3]); 7] = [
    ("today", TODAY, [2.29, 2.65, 4.09]),
    (
        "rotated",
        GroupedReads {
            rotated: true,
            ..TODAY
        },
        [2.29, 2.29, 3.29],
    ),
    (
        "by column",
        GroupedReads {
            by_column: true,
            ..TODAY
        },
        [1.07, 3.35, 5.69],
    ),
    (
        "rotated, by column",
        GroupedReads {
            rotated: true,
            by_column: true,
            ..TODAY
        },
        [1.07, 2.03, 3.20],
    ),
    (
        "rotated, by column, ids once",
        GroupedReads {
            rotated: true,
            by_column: true,
            ids_once: true,
            ..TODAY
        },
        [0.94, 1.93, 3.15],
    ),
    (
        "all",
        GroupedReads {
            rotated: true,
            overlapped: true,
            by_column: true,
            ids_once: true,
        },
        [0.60, 1.49, 2.83],
    ),
    (
        "rotated, overlapped",
        GroupedReads {
            rotated: true,
            overlapped: true,
            ..TODAY
        },
        [1.78, 1.78, 2.77],
    ),
];
const TODAY: GroupedReads = GroupedReads {
    rotated: false,
    overlapped: false,
    ids_once: false,
    by_column: false,
};
/// Units reading at once, and the experts of the weight beside its zero block; off the card
/// (`--ignored`, by hand) few of each.
const UNITS: [usize; 3] = if cfg!(feature = "silicon") {
    [1, 64, 120]
} else {
    [1, 2, 4]
};
const EXPERTS: usize = if cfg!(feature = "silicon") { 64 } else { 3 };
/// Pages a unit of the longer trace.
const ROUNDS: usize = if cfg!(feature = "silicon") { 5 } else { 2 };
/// What the best way must save a page at 64 units, in ms: 5% of a 662 ms chunk over its 48 visits.
const KILL_MS: f64 = 0.69;

/// The experts of `rounds` pages a unit: a round's all different while there are enough, and a
/// unit's different from round to round.
fn experts_of(units: usize, rounds: usize) -> Vec<u32> {
    (0..units * rounds)
        .map(|p| ((p + 7 * (p / units)) % EXPERTS) as u32)
        .collect()
}

/// Whether `got` is the exact product of every page's row `page % 32` by the block of `b` its id
/// names, at every 37th column and the last. A page that names block `skip` or past is not
/// looked at, but the last always is.
fn is_exactly_of(
    got: &[f32],
    shape: Shape,
    a: &[f32],
    b: &[f32],
    pid: &[u32],
    skip: Option<usize>,
) -> bool {
    let (k, n, bc) = (shape.a_cols(), shape.out_cols(), shape.b_dims()[1]);
    assert_eq!(got.len(), pid.len() * 32 * n);
    let defined = |p: usize, e: u32| p + 1 == pid.len() || skip.is_none_or(|s| (e as usize) < s);
    pid.iter().enumerate().all(|(p, &e)| {
        if !defined(p, e) {
            return true;
        }
        let i = p * 32 + p % 32;
        let first = e as usize * shape.block * 32;
        (0..n).step_by(37).chain([n - 1]).all(|j| {
            let at = |q: usize| match shape.mode {
                Routed::Columns => q * bc + first + j,
                Routed::Rows => (first + q) * bc + j,
            };
            let exact: f32 = (0..k).map(|q| a[i * k + q] * b[at(q)]).sum();
            got[i * n + j] == exact
        })
    })
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing, silicon tier: cargo xtask silicon --release --device 0 --filter step382_page_compute"
)]
fn pages_read_at_once() {
    // Small integers, as `a_page_computes_for`'s: exact in BFP8 and in every partial sum.
    let whole = |v: Vec<f32>| -> Vec<f32> { v.iter().map(|x| (2.0 * x).round()).collect() };
    let shapes = [Routed::Columns, Routed::Rows].map(|mode| Shape {
        mode,
        experts: EXPERTS,
        block: FF / 32,
        other: HIDDEN,
    });
    let host: Vec<[Vec<f32>; 2]> = shapes
        .iter()
        .map(|shape| {
            let most = UNITS[UNITS.len() - 1] * ROUNDS;
            [
                whole(values(51, most * 32 * shape.a_cols())),
                whole(shape.b_values(53)),
            ]
        })
        .collect();
    for (at, units) in UNITS.into_iter().enumerate() {
        let host = &host;
        with_session(TileChoice::Count(units), |s| {
            s.set_batching(true).unwrap();
            let f = Fidelity::HiFi4;
            // `[ms a page, bytes a page]` of each way, `gate`, `up` and `down` together.
            let mut pages = vec![[0.0f64; 2]; READS.len()];
            for (shape, [av, bv]) in shapes.iter().zip(host) {
                let shape = *shape;
                let k = shape.a_cols();
                let [br, bc] = shape.b_dims();
                // `up` is `gate` again.
                let times = match shape.mode {
                    Routed::Columns => 2.0,
                    Routed::Rows => 1.0,
                };
                // As the model stores them: `gate` and `up` a tile a channel (their columns no
                // multiple of 8), `down` by column.
                let [as_stored, by_column] = {
                    let stored = s.upload_bfp(bv, br, bc, BfpFormat::Bfp8).unwrap();
                    let laid = s
                        .upload_bfp_laid(bv, br, bc, BfpFormat::Bfp8, Layout::ByColumn)
                        .unwrap();
                    [stored, DramTensor::from_bfp(laid)]
                };
                let a = [1, ROUNDS].map(|rounds| {
                    let rows = units * rounds * 32;
                    s.upload(&av[..rows * k], rows, k).unwrap()
                });
                for (w, (way, reads, _)) in READS.iter().enumerate() {
                    let b = match reads.by_column {
                        true => &by_column,
                        false => &as_stored,
                    };
                    let mut us = [0.0; 2];
                    let mut read = [0; 2];
                    for (i, rounds) in [1, ROUNDS].into_iter().enumerate() {
                        let pid = experts_of(units, rounds);
                        let ids = s.upload_bits(&pid, pid.len(), 1, Elem::I32).unwrap();
                        let (a, block, mode) = (&a[i], shape.block, shape.mode);
                        read[i] = s
                            .matmul_grouped_reading_bytes(
                                a, b, &ids, block, mode, f, None, &pid, *reads,
                            )
                            .unwrap()
                            .iter()
                            .map(|u| u.read)
                            .sum();
                        let before = s.pipelined_blocks();
                        s.begin_trace().unwrap();
                        let c = s
                            .matmul_grouped_reading(
                                a,
                                b,
                                &ids,
                                block,
                                mode,
                                f,
                                Elem::F32,
                                None,
                                *reads,
                            )
                            .unwrap();
                        let trace = s.end_trace().unwrap();
                        assert_eq!(
                            s.pipelined_blocks() > before,
                            reads.overlapped,
                            "{way}: the schedule it names"
                        );
                        us[i] = replay_us(s, trace, REPLAYS[0], REPLAYS[1]);
                        s.release_trace(trace).unwrap();
                        let got = s.download(&c).unwrap();
                        let av = &av[..pid.len() * 32 * k];
                        assert!(
                            is_exactly_of(&got, shape, av, bv, &pid, None),
                            "{mode:?}, {units} units, {way}: the exact product"
                        );
                        let moved: Vec<u32> =
                            pid.iter().map(|e| (e + 1) % EXPERTS as u32).collect();
                        assert!(
                            !is_exactly_of(&got, shape, av, bv, &moved, None),
                            "{mode:?}, {units} units, {way}: the ids choose the experts"
                        );
                        s.free(c).unwrap();
                        s.free(ids).unwrap();
                    }
                    let more = (ROUNDS - 1) as f64;
                    let ms = (us[1] - us[0]) / more / 1e3;
                    let bytes = (read[1] - read[0]) as f64 / more / units as f64;
                    println!(
                        "MEASURE at once {:?}, {units} units, {way}: {ms:.3} ms a page, {:.2} GB/s \
                         a unit",
                        shape.mode,
                        bytes / ms / 1e6,
                    );
                    pages[w][0] += times * ms;
                    pages[w][1] += times * bytes;
                }
                for t in a.into_iter().chain([as_stored, by_column]) {
                    s.free(t).unwrap();
                }
            }
            let today = pages[0][0];
            for ((way, _, predicted), [ms, bytes]) in READS.iter().zip(&pages) {
                let rate = bytes / ms / 1e6;
                println!(
                    "MEASURE at once, {units} units, {way}: gate + up + down {ms:.3} ms a page \
                     (predicted {:.2}), {:.3} under today's, {rate:.2} GB/s a unit, {:.0} GB/s \
                     the card",
                    predicted[at],
                    today - ms,
                    rate * units as f64,
                );
                report(
                    &format!("expert page {way}, {units} units"),
                    "ms",
                    "host",
                    Stats::of([*ms]),
                );
            }
            // Off the card the times mean nothing.
            if cfg!(feature = "silicon") && units == 64 {
                let (way, best) = READS
                    .iter()
                    .zip(&pages)
                    .map(|(r, p)| (r.0, p[0]))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                println!(
                    "MEASURE at once, the line: {way} saves {:.3} ms a page at 64 units against \
                     {KILL_MS}: {}",
                    today - best,
                    if today - best < KILL_MS {
                        "killed"
                    } else {
                        "kept"
                    },
                );
            }
        });
    }
}

/// The ways timed at Qwen4's shapes. Overlap is left out (killed, `1797732712`).
const QWEN4_READS: [(&str, GroupedReads); 5] = [
    ("today", TODAY),
    (
        "rotated",
        GroupedReads {
            rotated: true,
            ..TODAY
        },
    ),
    (
        "by column",
        GroupedReads {
            by_column: true,
            ..TODAY
        },
    ),
    (
        "rotated, by column",
        GroupedReads {
            rotated: true,
            by_column: true,
            ..TODAY
        },
    ),
    (
        "by column, ids once",
        GroupedReads {
            by_column: true,
            ids_once: true,
            ..TODAY
        },
    ),
];
const QWEN4_HIDDEN: usize = 2048;
const QWEN4_FF: usize = 512;
/// The experts one of two cards holds, beside a zero block.
const QWEN4_EXPERTS: usize = if cfg!(feature = "silicon") { 128 } else { 3 };
/// Units reading at once: one; a 256-row chunk's short last round; R1's 128-row round of Inkling;
/// a full round.
const QWEN4_UNITS: [usize; 4] = if cfg!(feature = "silicon") {
    [1, 8, 64, 120]
} else {
    [1, 2, 2, 3]
};
/// `[pages, pages that hold tokens]` of a 128-row chunk, whose `gate` the profile timed, and of a
/// 256-row one: `ceil(8 t / 32) + E`, and the experts 4 and 8 picks each on average reach.
const QWEN4_CHUNKS: [[usize; 2]; 2] = if cfg!(feature = "silicon") {
    [[160, 126], [192, 128]]
} else {
    [[4, 2], [5, 3]]
};
/// `gate` in Qwen4's 128-row chunk, every page read (profile `1797728200`, card 0: the mean span of
/// its 8 samples), and how near this test must come before any way is judged.
const QWEN4_GATE_MS: f64 = 1.027;
const QWEN4_GATE_WITHIN: f64 = 0.10;
/// By column goes ahead from this many seconds of an 8,192-token prefill at 256 rows on two cards.
const QWEN4_BY_COLUMN_S: f64 = 0.5;
/// Rotation is open again from this share of a full round, on top of by column.
const QWEN4_ROTATION: f64 = 0.10;

/// [`with_session`], and the numbers `f` gives. A session runs in a forked child, whose memory the
/// test never sees, so they come back through a file.
fn session_giving(tile: TileChoice, f: impl FnOnce(&mut Sess<'_>) -> Vec<f64>) -> Vec<f64> {
    let path = std::env::temp_dir().join(format!("tt-step382-{}", std::process::id()));
    with_session(tile, |s| {
        let lines: Vec<String> = f(s).iter().map(f64::to_string).collect();
        std::fs::write(&path, lines.join("\n")).unwrap();
    });
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    text.lines().map(|x| x.parse().unwrap()).collect()
}

/// `pid`'s product as `reads` says: its median replay in us, after its result was checked to be the
/// exact product of the experts named and not that of the ids moved by one.
fn timed_exactly(
    s: &mut Sess<'_>,
    shape: Shape,
    [a, b]: [&DramTensor; 2],
    [av, bv]: [&[f32]; 2],
    pid: &[u32],
    skip: Option<usize>,
    (way, reads): (&str, GroupedReads),
) -> f64 {
    let what = format!("{:?}, {} pages, {way}", shape.mode, pid.len());
    let ids = s.upload_bits(pid, pid.len(), 1, Elem::I32).unwrap();
    let (block, mode, f) = (shape.block, shape.mode, Fidelity::HiFi4);
    s.begin_trace().unwrap();
    let c = s
        .matmul_grouped_reading(a, b, &ids, block, mode, f, Elem::F32, skip, reads)
        .unwrap();
    let trace = s.end_trace().unwrap();
    let us = replay_us(s, trace, REPLAYS[0], REPLAYS[1]);
    s.release_trace(trace).unwrap();
    let got = s.download(&c).unwrap();
    let av = &av[..pid.len() * 32 * shape.a_cols()];
    assert!(
        is_exactly_of(&got, shape, av, bv, pid, skip),
        "{what}: the exact product"
    );
    let experts = shape.experts as u32;
    let moved: Vec<u32> = pid
        .iter()
        .map(|&e| if e < experts { (e + 1) % experts } else { e })
        .collect();
    assert!(
        !is_exactly_of(&got, shape, av, bv, &moved, skip),
        "{what}: the ids choose the experts"
    );
    s.free(c).unwrap();
    s.free(ids).unwrap();
    us
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing, silicon tier: cargo xtask silicon --release --device 0 --filter step382_page_compute::qwen4"
)]
fn qwen4_pages_read_at_once() {
    const WAYS: usize = QWEN4_READS.len();
    let whole = |v: Vec<f32>| -> Vec<f32> { v.iter().map(|x| (2.0 * x).round()).collect() };
    let full = QWEN4_UNITS[QWEN4_UNITS.len() - 1];
    // `gate`, `up` and `down` together.
    let mut page_ms = [[0.0f64; WAYS]; QWEN4_UNITS.len()];
    let mut visit_ms = [0.0f64; WAYS];
    let mut gate_ms = 0.0;
    for mode in [Routed::Columns, Routed::Rows] {
        let shape = Shape {
            mode,
            experts: QWEN4_EXPERTS,
            block: QWEN4_FF / 32,
            other: QWEN4_HIDDEN,
        };
        // `up` is `gate` again.
        let times = if mode == Routed::Columns { 2.0 } else { 1.0 };
        let k = shape.a_cols();
        let [br, bc] = shape.b_dims();
        let most = (full * ROUNDS).max(QWEN4_CHUNKS[1][0]);
        let (av, bv) = (whole(values(51, most * 32 * k)), whole(shape.b_values(53)));
        let mut alone = [0.0f64; WAYS];
        for (at, units) in QWEN4_UNITS.into_iter().enumerate() {
            let (av, bv) = (&av[..], &bv[..]);
            // A page's ms each way; then, on all the units, `[a 256-row op, gate at 128 rows]` each
            // way (the second only of today's `gate`, else 0).
            let ms = session_giving(TileChoice::Count(units), |s| {
                let (mut pages, mut ops) = (Vec::new(), Vec::new());
                s.set_batching(true).unwrap();
                let b = s.upload_bfp(bv, br, bc, BfpFormat::Bfp8).unwrap();
                let laid = s.stored_layout(b.grid()).unwrap();
                assert_eq!(laid, Layout::ByColumn, "as the model stores it");
                let of = |s: &mut Sess<'_>, pid: &[u32], skip, way| {
                    let a = s
                        .upload(&av[..pid.len() * 32 * k], pid.len() * 32, k)
                        .unwrap();
                    let us = timed_exactly(s, shape, [&a, &b], [av, bv], pid, skip, way);
                    s.free(a).unwrap();
                    us
                };
                for (w, way) in QWEN4_READS.into_iter().enumerate() {
                    // A round's experts ascend over its units; a unit's differ round to round.
                    let experts = |rounds: usize| -> Vec<u32> {
                        (0..units * rounds)
                            .map(|p| ((p + 7 * (p / units)) % QWEN4_EXPERTS) as u32)
                            .collect()
                    };
                    let us = of(s, &experts(ROUNDS), None, way) - of(s, &experts(1), None, way);
                    let ms = us / (ROUNDS - 1) as f64 / 1e3;
                    println!(
                        "MEASURE qwen4 {mode:?}, {units} units, {}: {ms:.3} ms a page",
                        way.0
                    );
                    pages.push(ms);
                    if units != full {
                        continue;
                    }
                    // A whole op as a chunk runs it. One of one page has a replay's start and
                    // the op's ends, and a page.
                    let ends = of(s, &[0], None, way) / 1e3 - alone[w];
                    let mut op = |[pages, used]: [usize; 2], skip| {
                        let pid: Vec<u32> = (0..pages)
                            .map(|p| if p < used { p } else { QWEN4_EXPERTS } as u32)
                            .collect();
                        of(s, &pid, skip, way) / 1e3 - ends
                    };
                    ops.push(op(QWEN4_CHUNKS[1], Some(QWEN4_EXPERTS)));
                    ops.push(match (w, mode) {
                        (0, Routed::Columns) => op(QWEN4_CHUNKS[0], None),
                        _ => 0.0,
                    });
                }
                s.free(b).unwrap();
                pages.extend(ops);
                pages
            });
            let whole_ops = if units == full { 2 * WAYS } else { 0 };
            assert_eq!(ms.len(), WAYS + whole_ops, "every number came back");
            for w in 0..WAYS {
                page_ms[at][w] += times * ms[w];
                if units == 1 {
                    alone[w] = ms[w];
                }
                if units == full {
                    visit_ms[w] += times * ms[WAYS + 2 * w];
                    gate_ms += ms[WAYS + 2 * w + 1];
                }
            }
        }
    }
    for (units, ms) in QWEN4_UNITS.iter().zip(&page_ms) {
        for ((way, _), ms) in QWEN4_READS.iter().zip(ms) {
            println!("MEASURE qwen4, {units} units, {way}: gate + up + down {ms:.3} ms a page");
            report(
                &format!("qwen4 expert page {way}, {units} units"),
                "ms",
                "host",
                Stats::of([*ms]),
            );
        }
    }
    // Off the card the times mean nothing.
    if !cfg!(feature = "silicon") {
        return;
    }
    let off = gate_ms / QWEN4_GATE_MS - 1.0;
    println!(
        "MEASURE qwen4, the check: gate over 160 pages, all read, {gate_ms:.3} ms against the \
         profile's {QWEN4_GATE_MS}, {:+.0}%: {}",
        100.0 * off,
        if off.abs() <= QWEN4_GATE_WITHIN {
            "near enough to judge"
        } else {
            "NOT near enough: judge no way below"
        }
    );
    let [_, short, middle, round] = page_ms;
    // Pages that hold tokens, over the rounds they take: 128 on two cards; all 256 on a pipeline's
    // card, whose last 16 and the last page (always read) lie between 8 and 64 units.
    let two = |w: usize| round[w] + short[w];
    let pipeline = |w: usize| {
        let last = short[w] + (middle[w] - short[w]) * (17.0 - 8.0) / (64.0 - 8.0);
        2.0 * round[w] + last
    };
    let saved = |f: &dyn Fn(usize) -> f64, w: usize, visits: f64| (f(0) - f(w)) * visits / 1e3;
    for (w, (way, _)) in QWEN4_READS.iter().enumerate() {
        println!(
            "MEASURE qwen4, {way}: a visit {:.3} ms by rounds, {:.3} timed whole; of an 8k prefill \
             it saves, two cards: {:.2} s at 256 rows ({:.2} by the whole op), {:.2} at 512; a \
             pipeline card of 20 layers: {:.2} at 256, {:.2} at 512",
            two(w),
            visit_ms[w],
            saved(&two, w, 40.0 * 32.0),
            saved(&|w| visit_ms[w], w, 40.0 * 32.0),
            saved(&two, w, 40.0 * 16.0),
            saved(&pipeline, w, 20.0 * 32.0),
            saved(&pipeline, w, 20.0 * 16.0),
        );
    }
    if off.abs() > QWEN4_GATE_WITHIN {
        return;
    }
    let best = saved(&two, 2, 1280.0).max(saved(&two, 4, 1280.0));
    println!(
        "MEASURE qwen4, the by-column line: {best:.2} s against {QWEN4_BY_COLUMN_S}: {}",
        if best >= QWEN4_BY_COLUMN_S {
            "goes ahead"
        } else {
            "killed"
        }
    );
    let rotation = 1.0 - round[3] / round[2];
    println!(
        "MEASURE qwen4, the rotation line: {:.1}% off a full round by column against {:.0}%: {}",
        100.0 * rotation,
        100.0 * QWEN4_ROTATION,
        if rotation >= QWEN4_ROTATION {
            "open again"
        } else {
            "stays killed"
        }
    );
}
