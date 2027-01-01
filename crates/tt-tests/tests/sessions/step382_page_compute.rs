//! What one expert page computes for on a unit (`docs/guide/mixture-of-experts.md`): `gate`, `up`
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
//! `cargo xtask silicon --release --device 0 --filter step382_page_compute`

use tt_isa::format::TileFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::profile_mode::OpBytes;
use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{probe_skip_block_gathers, DramTensor, Elem, Grouped, Pad, Routed};
use tt_tests::backend::{with_session, Sess};
use tt_tests::bench::{replay_us, report, Stats};
use tt_tests::data::unit_floats;
use tt_tests::grouped::{bfp8_slot, weight, Shape};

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
/// (`docs/guide/mixture-of-experts.md`).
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
        s.matmul_grouped(
            &Grouped {
                a,
                b,
                pid,
                block: shape.block,
                mode: shape.mode,
                skip,
            },
            f,
            Elem::F32,
        )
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
        s.matmul_grouped_bytes(
            &Grouped {
                a,
                b: &o.b,
                pid: &held,
                block: o.shape.block,
                mode: o.shape.mode,
                skip,
            },
            f,
            &pid,
        )
        .unwrap()
    });
    s.free(held).unwrap();
    assert_eq!(units.len(), 1, "one unit");
    units[0]
}

/// The operands of both routed products in both formats, each arm's read form checked against the exact product.
fn checked_operands(s: &mut Sess<'_>) -> Vec<Operands> {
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
            unit_floats(seed, n)
                .iter()
                .map(|x| (2.0 * x).round())
                .collect()
        };
        let k = shape.a_cols();
        let [br, bc] = shape.b_dims();
        let (av, bv) = (whole(41, PAGES * 32 * k), whole(43, br * bc));
        // Odd integers of eight significant bits, +-129 to +-255: BF16 holds them, and HiFi2's
        // phases take seven, so it multiplies the even integer below each (towards zero).
        let wide: Vec<f32> = unit_floats(47, 32 * k)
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
    operands
}

/// The arms' compute, ms a page, against [`LINE_MS`]. Off the card the times mean nothing, so nothing is concluded from
/// them.
fn print_line(computes: &[(String, f64)]) {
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
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing, silicon tier: cargo xtask silicon --release --device 0 --filter step382_page_compute"
)]
fn a_page_computes_for() {
    with_session(TileChoice::Count(1), |s| {
        s.set_batching(true).unwrap();
        let operands = checked_operands(s);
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
                            assert_eq!(
                                [all.a, all.b, all.read, all.reads],
                                [0; 4],
                                "reads nothing"
                            );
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
                    let floor = pairs * 16.0 * f64::from(phases) / GHZ / 1e6;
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
        print_line(&computes);
        for o in operands {
            for t in [o.one, o.all, o.b] {
                s.free(t).unwrap();
            }
        }
    });
}
