//! What one expert page computes for on a unit (`docs/plans/operand-reuse.md` §4.2): `gate`, `up`
//! and `down` over one tile row at Inkling 2 Mini's shapes (hidden 2304, `ff` 1152), an F32 `A`
//! against BFP8 experts at HiFi4, the fidelity the model's products run at (`TtConfig`'s default;
//! neither contract changes it). 2,048-row chunks are bound by traffic below [`LINE_MS`] a page and
//! by compute above it.
//!
//! One unit, its pages one after another, each time a replayed trace of nine pages less one of one
//! page, over eight, so a replay's start and the op's ends drop out. Three forms:
//! - **compute**: no gather at all (`tensor::probe_skip_block_gathers`), the operands whatever the
//!   slots hold. This is the number the line is for. Packing and the results' writes stay in it.
//! - **skipped**: a page that holds no tokens, as R1 runs it: the same and its id's read a job.
//! - **read**: the whole page, the only unit reading.
//!
//! What is checked: the read form is the exact integer product; the host's count of the compute
//! form's jobs reads **nothing**, and of a skipped page's only id tiles, where the same count of
//! the read form finds each operand once a page (the control: a count that could not see a read
//! would pass the first two); and no form runs faster than its `MVMUL`s alone take.
//!
//! `cargo xtask silicon --release --device 0 --filter step382_page_compute`

use tt_isa::format::TileFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::profile_mode::OpBytes;
use tt_kernels::session::TileChoice;
use tt_kernels::tensor::{probe_skip_block_gathers, DramTensor, Elem, Routed};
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

#[derive(Copy, Clone, Debug, PartialEq)]
enum Form {
    Read,
    Skipped,
    Compute,
}

/// A product's operands: one page of `A` and [`PAGES`] of them, one expert and the zero block.
struct Operands {
    shape: Shape,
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
    o: &Operands,
    pid: &DramTensor,
    f: Fidelity,
    form: Form,
) -> DramTensor {
    let a = o.a(pid.rows);
    let skip = ids(form, 1).1;
    run(form, || {
        s.matmul_grouped_skipping(
            a,
            &o.b,
            pid,
            o.shape.block,
            o.shape.mode,
            f,
            Elem::F32,
            skip,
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
    let out = product(s, o, &pid, f, form);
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
            // Small integers: exact in BFP8 and in every partial sum.
            let whole = |seed, n| -> Vec<f32> {
                values(seed, n).iter().map(|x| (2.0 * x).round()).collect()
            };
            let (rows, k, n) = (PAGES * 32, shape.a_cols(), shape.out_cols());
            let [br, bc] = shape.b_dims();
            let (av, bv) = (whole(41, rows * k), whole(43, br * bc));
            let o = Operands {
                shape,
                one: s.upload(&av[..32 * k], 32, k).unwrap(),
                all: s.upload(&av, rows, k).unwrap(),
                b: weight(s, &bv, [br, bc]),
            };
            let pid = s.upload_bits(&[0; PAGES], PAGES, 1, Elem::I32).unwrap();
            for f in [Fidelity::HiFi4, Fidelity::HiFi2] {
                let c = product(s, &o, &pid, f, Form::Read);
                let got = s.download(&c).unwrap();
                s.free(c).unwrap();
                for i in (0..rows).step_by(7) {
                    for j in (0..n).step_by(37).chain([n - 1]) {
                        // The expert is block 0: `B`'s first `K` rows and `N` columns.
                        let exact: f32 = (0..k).map(|q| av[i * k + q] * bv[q * bc + j]).sum();
                        assert_eq!(got[i * n + j], exact, "{mode:?} {f:?} ({i}, {j})");
                    }
                }
            }
            s.free(pid).unwrap();
            operands.push(o);
        }

        let more = (PAGES - 1) as u64;
        let tile = TileFormat::FP32.slot_bytes();
        for (f, phases) in [(Fidelity::HiFi4, 4), (Fidelity::HiFi2, 2)] {
            let mut page_ms = [0.0; 3];
            for (i, form) in [Form::Read, Form::Skipped, Form::Compute]
                .into_iter()
                .enumerate()
            {
                for o in &operands {
                    let (one, all) = (bytes(s, o, f, form, 1), bytes(s, o, f, form, PAGES));
                    let block = o.shape.block_tiles() * bfp8_slot();
                    let row = (o.shape.a_cols() / 32) as u64 * tile;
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
                        "MEASURE page {form:?} {f:?} {:?}: {ms:.3} ms a page, {:.1} ns a tile \
                         pair (the MVMULs alone {floor:.3} ms); a page reads A {} B {} other {} \
                         bytes",
                        o.shape.mode,
                        ms * 1e6 / pairs,
                        extra[0] / more,
                        extra[1] / more,
                        (extra[2] - extra[0] - extra[1]) / more,
                    );
                    assert!(ms >= floor, "{form:?} {f:?}: faster than its MVMULs");
                    page_ms[i] += times * ms;
                }
            }
            let [read, skipped, compute] = page_ms;
            println!(
                "MEASURE page {f:?}, gate + up + down on one unit: compute {compute:.3} ms, as R1 \
                 skips it {skipped:.3}, read alone on the card {read:.3}"
            );
            for (form, ms) in [("compute", compute), ("skipped", skipped), ("read", read)] {
                report(
                    &format!("expert page {form} {f:?}"),
                    "ms",
                    "host",
                    Stats::of([ms]),
                );
            }
            assert!(read > compute, "{f:?}: the reads cost something");
            if cfg!(feature = "silicon") && f == Fidelity::HiFi4 {
                println!(
                    "MEASURE page line: {compute:.3} ms against {LINE_MS}: 2,048-row chunks are \
                     bound by {}",
                    if compute < LINE_MS {
                        "traffic"
                    } else {
                        "compute"
                    }
                );
            }
        }
        for o in operands {
            for t in [o.one, o.all, o.b] {
                s.free(t).unwrap();
            }
        }
    });
}
