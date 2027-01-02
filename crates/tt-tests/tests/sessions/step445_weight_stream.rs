//! A dense product whose partials never leave `Dst` (`tt_kernels::matmul::weight_stream`): a unit
//! runs a `2 x 4` subblock's whole `K` and packs once, `A`'s strip resident, `B` streamed past.
//!
//! The claim: the blocked product's bits at the same fidelity, over values whose sums round and
//! signed zeros, subnormals, infinities and NaNs, with `K` on one unit and cut over two (the
//! partial handed on), ragged strips, subblocks and chunks. Each unit leaves its credit words at
//! zero. The negative control: chunks multicast one tile past their slots change the product.
//!
//! A BFP8 result is the F32 product's values as the host's packer rounds them (`tt_tests::bfp8`), by
//! the stream and by the product that is converted after it.
//!
//! What ttsim cannot show, its requests completing in order, a slot overwritten in use, the unit
//! tests' random interleavings and the card's replays do. A BF16 result, and the planner's own
//! choice of a stream in a trace, on a card only: ttsim refuses a BF16 pack and has no grid of
//! strips enough.

use tt_isa::dm::{credit_word, CREDIT_WORDS};
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::weight_stream::{self, Feed, Shape, Streamed};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
#[cfg(feature = "silicon")]
use tt_kernels::tensor::{Bf16Rounding, ResultAs};
use tt_kernels::tensor::{DramTensor, Elem};
use tt_tests::backend::with_session;
use tt_tests::harness::BUDGET;
use tt_tests::kept::runs_again;

/// Values whose sums round, so a product's terms and order show in its bits, with the special
/// values sprinkled in.
fn values(n: usize, seed: usize, special: bool) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0 + ((i * 7 + seed) % 5) as f32 * 1e-3)
        .collect();
    if special {
        let special = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(0x007f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
        ];
        for (i, s) in special.into_iter().enumerate() {
            v[(i * 977 + seed * 31) % n] = s;
        }
    }
    v
}

fn zeroed<T: tt_device::Transport>(s: &mut Session<T>) {
    s.sync().unwrap();
    let tiles = s.tiles();
    let d = s.device();
    let w = d.alloc_window(tt_device::tlb::WindowKind::TwoMib).unwrap();
    for t in tiles {
        for i in 0..CREDIT_WORDS {
            assert_eq!(
                d.read32(&w, t, u64::from(credit_word(i))).unwrap(),
                0,
                "{t:?} word {i}"
            );
        }
    }
    d.free_window(w);
}

/// `(result, K, result) tiles`, the cut, the feed.
type Case = ([usize; 3], Shape, Feed);

const CASES: [Case; 8] = [
    (
        [2, 6, 4],
        Shape {
            rows: 2,
            kq: 3,
            parts: 1,
            groups: 1,
            ring: 2,
        },
        Feed::Own,
    ),
    (
        [3, 5, 7],
        Shape {
            rows: 2,
            kq: 2,
            parts: 1,
            groups: 1,
            ring: 3,
        },
        Feed::Own,
    ),
    (
        [4, 11, 10],
        Shape {
            rows: 2,
            kq: 2,
            parts: 2,
            groups: 1,
            ring: 3,
        },
        Feed::Own,
    ),
    (
        [2, 6, 9],
        Shape {
            rows: 1,
            kq: 1,
            parts: 2,
            groups: 1,
            ring: 2,
        },
        Feed::Own,
    ),
    (
        [5, 7, 14],
        Shape {
            rows: 2,
            kq: 2,
            parts: 1,
            groups: 2,
            ring: 3,
        },
        Feed::Stream,
    ),
    (
        [7, 14, 23],
        Shape {
            rows: 2,
            kq: 2,
            parts: 2,
            groups: 1,
            ring: 4,
        },
        Feed::Stream,
    ),
    (
        [3, 10, 5],
        Shape {
            rows: 1,
            kq: 1,
            parts: 2,
            groups: 1,
            ring: 3,
        },
        Feed::Stream,
    ),
    (
        [4, 12, 9],
        Shape {
            rows: 2,
            kq: 1,
            parts: 4,
            groups: 1,
            ring: 4,
        },
        Feed::Stream,
    ),
];

fn check<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
    (tiles, shape, feed): Case,
    fidelity: Fidelity,
    out: Elem,
    what: &str,
) {
    let want = s
        .matmul_dram_as(a, b, (SrcRoute::Tf32FromFp32, fidelity), BUDGET * 40, out)
        .unwrap();
    let got = runs_again(s, what, |s| {
        let product = Streamed {
            a,
            b,
            shape,
            feed,
            fidelity,
            out: out.into(),
        };
        s.matmul_weight_stream(product, BUDGET * 40)
            .unwrap_or_else(|e| panic!("{what} {tiles:?} {shape:?} {feed:?}: {e}"))
    });
    let [w, g] = [&want, &got].map(|t| match out {
        Elem::F32 => s.download(t).unwrap(),
        _ => {
            let f = s.bf16_to_f32(&t.as_bf16().unwrap()).unwrap();
            let v = s.download(&f).unwrap();
            s.free(f).unwrap();
            v
        }
    });
    for (i, (x, y)) in g.iter().zip(&w).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what} {tiles:?} {shape:?} {feed:?} {fidelity:?}: element {i}: {x} vs {y}"
        );
    }
    s.free(want).unwrap();
    s.free(got).unwrap();
    zeroed(s);
}

/// The formats a model holds a streamed weight in, and the fidelities each is streamed at.
const STORED: [(TileFormat, &[Fidelity]); 4] = [
    (TileFormat::BF16, &[Fidelity::HiFi2]),
    (TileFormat::BFP8, &[Fidelity::HiFi2, Fidelity::Lo]),
    (TileFormat::BFP4, &[Fidelity::HiFi2]),
    (TileFormat::BFP2, &[Fidelity::HiFi2]),
];

/// A BF16 `A` and a `B` stored as `format` (BF16 or a block-float one), of `[m, k, n]` tiles.
fn operands<T: tt_device::Transport>(
    s: &mut Session<T>,
    [m, k, n]: [usize; 3],
    format: TileFormat,
) -> (DramTensor, DramTensor) {
    let a: Vec<u16> = values(m * k * 1024, 3, false)
        .iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect();
    let a = s.upload_bf16(&a, m * 32, k * 32).unwrap();
    let a = DramTensor::from_bf16(a, tt_kernels::tensor::Pad::Zero);
    let b = values(k * n * 1024, 5, false);
    let b = match BfpFormat::of(format) {
        Some(format) => s.upload_bfp(&b, k * 32, n * 32, format).unwrap(),
        None => {
            let bits: Vec<u16> = b.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            s.upload_bf16_weight(&bits, k * 32, n * 32).unwrap()
        }
    };
    (a, b)
}

/// `case` over a BF16 `A` and a stored `B`, as a model holds them.
#[test]
fn packed_operands_give_the_blocked_products_bits() {
    with_session(TileChoice::Rect { rows: 2, cols: 4 }, |s| {
        s.set_column_weights(true).unwrap();
        for case @ ([m, k, n], ..) in CASES {
            // ttsim refuses a BFP2 operand (`docs/learnings/ttsim-divergence.md`, row 121).
            let on_card = cfg!(feature = "silicon");
            for (format, fidelities) in STORED
                .into_iter()
                .filter(|&(f, _)| on_card || f != TileFormat::BFP2)
            {
                let (a, b) = operands(s, [m, k, n], format);
                let what = format!("BF16 x {format:?}");
                for &fidelity in fidelities {
                    check(s, &a, &b, case, fidelity, Elem::F32, &what);
                }
                s.free(a).unwrap();
                s.free(b).unwrap();
            }
        }
    });
}

#[test]
fn the_partials_kept_in_dst_give_the_blocked_products_bits() {
    with_session(TileChoice::Rect { rows: 2, cols: 4 }, |s| {
        for case @ ([m, k, n], ..) in CASES {
            for special in [false, true] {
                let (a, b) = (
                    values(m * k * 1024, 3, special),
                    values(k * n * 1024, 5, special),
                );
                let a = s.upload(&a, m * 32, k * 32).unwrap();
                let b = s.upload(&b, k * 32, n * 32).unwrap();
                for fidelity in [Fidelity::HiFi4, Fidelity::HiFi2] {
                    check(s, &a, &b, case, fidelity, Elem::F32, "F32");
                }
                s.free(a).unwrap();
                s.free(b).unwrap();
            }
        }
    });
}

/// Each rectangle's `B` sent by a unit that computes nothing, over products whose units leave a row of tiles
/// free beside their rectangles.
#[test]
fn spare_senders_give_the_blocked_products_bits() {
    with_session(TileChoice::Rect { rows: 3, cols: 4 }, |s| {
        for ([m, k, n], shape, _) in [CASES[5], CASES[7]] {
            let a = values(m * k * 1024, 3, true);
            let b = values(k * n * 1024, 5, true);
            let a = s.upload(&a, m * 32, k * 32).unwrap();
            let b = s.upload(&b, k * 32, n * 32).unwrap();
            let spare = ([m, k, n], shape, Feed::Spare);
            check(s, &a, &b, spare, Fidelity::HiFi2, Elem::F32, "F32");
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
    });
}

#[test]
fn a_misrouted_chunk_changes_the_product() {
    misrouted(TileChoice::Rect { rows: 2, cols: 4 }, CASES[4]);
    let (tiles, shape, _) = CASES[5];
    let spare = (tiles, shape, Feed::Spare);
    misrouted(TileChoice::Rect { rows: 3, cols: 4 }, spare);
}

fn misrouted(units: TileChoice, ([m, k, n], shape, feed): Case) {
    with_session(units, |s| {
        let a = values(m * k * 1024, 3, false);
        let b = values(k * n * 1024, 5, false);
        let a = s.upload(&a, m * 32, k * 32).unwrap();
        let b = s.upload(&b, k * 32, n * 32).unwrap();
        let mut run = |misroute: bool| {
            weight_stream::probe_misroute(misroute);
            let product = Streamed {
                a: &a,
                b: &b,
                shape,
                feed,
                fidelity: Fidelity::HiFi2,
                out: Elem::F32.into(),
            };
            let c = s.matmul_weight_stream(product, BUDGET * 40).unwrap();
            weight_stream::probe_misroute(false);
            let v = s.download(&c).unwrap();
            s.free(c).unwrap();
            v
        };
        let (right, wrong) = (run(false), run(true));
        let differ = right
            .iter()
            .zip(&wrong)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert!(
            differ > right.len() / 4,
            "{differ} of {} values",
            right.len()
        );
    });
}

/// A product cancelled at any moment leaves no role inside a kernel, where nothing would free it: a chunk
/// that starts while the one before runs ([`tt_isa::dataflow::overlap`]) is started by T0 for all three
/// roles or by none. Each round cancels a little later, until the product is done first; what follows
/// a round has the product's bits.
#[test]
fn a_product_cancelled_at_any_moment_leaves_no_role_in_a_kernel() {
    use tt_isa::dm::MoverError;
    use tt_isa::mailbox::{role::Mailbox, status};
    const POLLS: u32 = 200_000;
    // A chunk's kernel takes a few hundred.
    const CYCLES: u32 = 64;
    const STEP: std::time::Duration = std::time::Duration::from_micros(1);
    with_session(TileChoice::Count(1), |s| {
        // On silicon the product also has to outlast the host's way to its first cancel.
        let simulated = s.is_simulated();
        let [m, k, n] = [2, if simulated { 12 } else { 72 }, 8];
        let a = s.upload(&values(m * k * 1024, 3, false), m * 32, k * 32);
        let b = s.upload(&values(k * n * 1024, 5, false), k * 32, n * 32);
        let (a, b) = (a.unwrap(), b.unwrap());
        let product = Streamed {
            a: &a,
            b: &b,
            shape: Shape {
                rows: 2,
                kq: 3,
                parts: 1,
                groups: 1,
                ring: 2,
            },
            feed: Feed::Own,
            fidelity: Fidelity::HiFi2,
            out: Elem::F32.into(),
        };
        let want = s.matmul_weight_stream(product, BUDGET * 40).unwrap();
        let want = s.download(&want).unwrap();
        let (mut cancelled, mut polls) = (0, 0);
        loop {
            s.begin_trace().unwrap();
            let c = s.matmul_weight_stream(product, BUDGET * 40).unwrap();
            let trace = s.end_trace().unwrap();
            let tile = s.tile();
            let w = (s.device())
                .alloc_window(tt_device::tlb::WindowKind::TwoMib)
                .unwrap();
            s.replay(trace).unwrap();
            let started = std::time::Instant::now();
            let d = s.device();
            for _ in 0..polls {
                d.tick(CYCLES);
            }
            // Silicon's clock runs by itself.
            while !simulated && started.elapsed() < STEP * polls {
                std::hint::spin_loop();
            }
            d.write32(&w, tile, tt_isa::dataflow::ABORT, MoverError::OP.word())
                .unwrap();
            let out = (0..POLLS).any(|_| {
                d.tick(CYCLES);
                (0..3).all(|role| {
                    let of = Mailbox::of(role);
                    let [at, ack, generation] = [of.status(), of.ack(), of.generation()]
                        .map(|at| d.read32(&w, tile, at).unwrap());
                    at == status::PANICKED || ack == generation
                })
            });
            d.free_window(w);
            assert!(
                out,
                "a role is still in a kernel, cancelled after {polls} polls"
            );
            let done = s.sync().is_ok();
            if done {
                let got = s.download(&c).unwrap();
                assert!(got
                    .iter()
                    .zip(&want)
                    .all(|(x, y)| x.to_bits() == y.to_bits()));
            }
            s.release_trace(trace).unwrap();
            s.free(c).unwrap();
            let again = s.matmul_weight_stream(product, BUDGET * 40).unwrap();
            let got = s.download(&again).unwrap();
            s.free(again).unwrap();
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "the product after a round of {polls} polls"
            );
            // Before its region begins a cancel is forgotten, and after its end it comes too late.
            if done && cancelled > 0 {
                break;
            }
            assert!(polls < 1_000, "no round was cancelled");
            cancelled += u32::from(!done);
            polls += 1;
        }
        // Some while its chunks ran: a product has eight or more.
        println!("{cancelled} of {polls} rounds were cancelled");
        assert!(cancelled >= 8, "{cancelled} rounds were cancelled");
    });
}

/// In a trace the session streams a product of a chunk's shape by itself, into BF16 and F32, eager
/// bits kept over replays; the same product with the choice off is the reference.
#[cfg(feature = "silicon")]
#[test]
fn a_captured_chunk_product_streams_and_replays_bit_for_bit() {
    captured(&[
        ([30, 64, 208], Elem::BF16.into(), TileFormat::BFP8),
        ([30, 64, 208], Elem::F32.into(), TileFormat::BFP8),
        ([30, 312, 208], Elem::BF16.into(), TileFormat::BFP8),
        ([29, 208, 136], Elem::BF16.into(), TileFormat::BFP8),
        ([30, 64, 208], BY_THE_PACKER, TileFormat::BFP8),
        ([29, 208, 136], BY_THE_PACKER, TileFormat::BFP8),
    ]);
}

/// The same of the weights a quantized model holds in fewer bits.
#[cfg(feature = "silicon")]
#[test]
fn a_captured_product_of_a_narrower_weight_streams_and_replays_bit_for_bit() {
    captured(&[
        ([30, 64, 208], Elem::BF16.into(), TileFormat::BFP4),
        ([30, 312, 208], Elem::BF16.into(), TileFormat::BFP4),
        ([29, 208, 136], Elem::BF16.into(), TileFormat::BFP2),
    ]);
}

#[cfg(feature = "silicon")]
const BY_THE_PACKER: ResultAs = ResultAs {
    elem: Elem::BF16,
    rounding: Bf16Rounding::TiesAway,
    sums: tt_kernels::tensor::SumOrder::Ascending,
};

#[cfg(feature = "silicon")]
fn captured(cases: &[([usize; 3], ResultAs, TileFormat)]) {
    with_session(TileChoice::All, |s| {
        // Every replay of the trace reads and writes the same slots again.
        const REPLAYS: usize = 20;
        for &([m, k, n], out, stored) in cases {
            let began = std::time::Instant::now();
            let (a, b) = operands(s, [m, k, n], stored);
            let mut traced = |stream: bool| {
                s.set_weight_stream(stream);
                let before = weight_stream::built();
                s.begin_trace().unwrap();
                let c = s
                    .matmul_dram_as(
                        &a,
                        &b,
                        (SrcRoute::Tf32FromFp32, Fidelity::HiFi2),
                        BUDGET,
                        out,
                    )
                    .unwrap();
                let id = s.end_trace().unwrap();
                assert_eq!(
                    weight_stream::built() > before,
                    stream,
                    "[{m}, {k}, {n}] {stored:?}"
                );
                for _ in 0..REPLAYS {
                    s.replay(id).unwrap();
                }
                s.sync().unwrap();
                let v = match out.elem {
                    Elem::F32 => s.download(&c).unwrap(),
                    _ => {
                        let f = s.bf16_to_f32(&c.as_bf16().unwrap()).unwrap();
                        let v = s.download(&f).unwrap();
                        s.free(f).unwrap();
                        v
                    }
                };
                s.release_trace(id).unwrap();
                s.free(c).unwrap();
                v
            };
            let (want, got) = (traced(false), traced(true));
            let differ = want
                .iter()
                .zip(&got)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                differ,
                0,
                "[{m}, {k}, {n}] {out:?} {stored:?}: of {}",
                want.len()
            );
            s.free(a).unwrap();
            s.free(b).unwrap();
            zeroed(s);
            println!(
                "[{m}, {k}, {n}] {out:?} {stored:?}: {:.1?}",
                began.elapsed()
            );
        }
    });
}

/// A product of a chunk's shape into BFP8, which the stream packs itself, and of a step's, made in
/// F32 and converted: both the host packer's rounding of the F32 product, over replays. The control:
/// that is not the F32 product, nor its BF16 rounding.
#[cfg(feature = "silicon")]
#[test]
fn a_bfp8_result_is_the_f32_products_values_packed() {
    use tt_tests::bfp8::round_trip;
    with_session(TileChoice::All, |s| {
        const REPLAYS: usize = 20;
        // `(tiles, rows, weight, streamed)`: whole tile rows, one of them ragged, and a step's few.
        for ([k, n], rows, weight, streamed) in [
            ([64, 208], 960, BfpFormat::Bfp8, true),
            ([312, 208], 960, BfpFormat::Bfp8, true),
            ([64, 208], 960, BfpFormat::Bfp4, true),
            ([64, 208], 960, BfpFormat::Bfp2, true),
            ([64, 208], 950, BfpFormat::Bfp8, false),
            ([64, 208], 32, BfpFormat::Bfp8, false),
            ([64, 208], 32, BfpFormat::Bfp4, false),
        ] {
            let (cols, inner) = (n * 32, k * 32);
            let short = |x: &f32| (x.to_bits() >> 16) as u16;
            let a: Vec<u16> = values(rows * inner, 3, false).iter().map(short).collect();
            let a = s.upload_bf16(&a, rows, inner).unwrap();
            let a = DramTensor::from_bf16(a, tt_kernels::tensor::Pad::Zero);
            let b = values(inner * cols, 5, false);
            let b = s.upload_bfp(&b, inner, cols, weight).unwrap();
            let mut traced = |out: Elem| {
                let before = weight_stream::built();
                s.begin_trace().unwrap();
                let c = s
                    .matmul_dram_as(
                        &a,
                        &b,
                        (SrcRoute::Tf32FromFp32, Fidelity::HiFi2),
                        BUDGET,
                        out,
                    )
                    .unwrap();
                let id = s.end_trace().unwrap();
                if streamed {
                    assert!(
                        weight_stream::built() > before,
                        "[{rows}, {k}, {n}] {out:?} {weight:?}"
                    );
                }
                for _ in 0..REPLAYS {
                    s.replay(id).unwrap();
                }
                s.sync().unwrap();
                let v = match out {
                    Elem::F32 => s.download(&c).unwrap(),
                    _ => s.download_bfp(&c.as_bfp().unwrap()).unwrap(),
                };
                s.release_trace(id).unwrap();
                s.free(c).unwrap();
                v
            };
            let (wide, got) = (traced(Elem::F32), traced(Elem::BFP8));
            let want = round_trip(&wide, rows, cols);
            let differ = |x: &[f32], y: &[f32]| {
                let pairs = x.iter().zip(y);
                pairs.filter(|(x, y)| x.to_bits() != y.to_bits()).count()
            };
            assert_eq!(
                differ(&got, &want),
                0,
                "[{rows}, {k}, {n}] {weight:?}: of {}",
                want.len()
            );
            let bf16: Vec<f32> = wide
                .iter()
                .map(|x| f32::from_bits(u32::from(short(x)) << 16))
                .collect();
            assert!(
                differ(&got, &bf16) > want.len() / 4,
                "BFP8 rounds more than BF16"
            );
            s.free(a).unwrap();
            s.free(b).unwrap();
            zeroed(s);
        }
    });
}

/// Two streams, one after the other in one trace, between ops that depend on neither: a capture
/// drops the barriers its data does not need, so units leave an op while others are in it, and both
/// streams count in the same credit words. Every result against the blocked products', replayed.
#[cfg(feature = "silicon")]
#[test]
fn streams_among_ops_without_barriers_between_them_replay_bit_for_bit() {
    use tt_kernels::{kind, tensor::Eltwise};
    with_session(TileChoice::All, |s| {
        const REPLAYS: usize = 20;
        let [m, k, n] = [30, 64, 208];
        let bfp8 = BfpFormat::of(TileFormat::BFP8).unwrap();
        let a: Vec<u16> = values(m * k * 1024, 3, false)
            .iter()
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect();
        let a = s.upload_bf16(&a, m * 32, k * 32).unwrap();
        let a = DramTensor::from_bf16(a, tt_kernels::tensor::Pad::Zero);
        let [b, d] = [5, 7].map(|seed| {
            let b = values(k * n * 1024, seed, false);
            s.upload_bfp(&b, k * 32, n * 32, bfp8).unwrap()
        });
        let [x, y] = [11, 13].map(|seed| {
            let x = values(m * k * 1024, seed, false);
            s.upload(&x, m * 32, k * 32).unwrap()
        });
        let mut traced = |stream: bool| {
            s.set_weight_stream(stream);
            let before = weight_stream::built();
            s.begin_trace().unwrap();
            let product = |s: &mut Session<_>, b: &DramTensor| {
                let route = SrcRoute::Tf32FromFp32;
                s.matmul_dram_as(&a, b, (route, Fidelity::HiFi2), BUDGET, Elem::F32)
                    .unwrap()
            };
            let op = |s: &mut Session<_>, kind: tt_kernels::sfpu::SfpuOp| {
                let op = Eltwise {
                    scalar2: 0.0,
                    kind,
                    scalar: 0.0,
                };
                s.eltwise(op, &x, Some(&y)).unwrap()
            };
            let outs = [
                op(s, kind::ADD),
                product(s, &b),
                product(s, &d),
                op(s, kind::MUL),
                product(s, &b),
            ];
            let id = s.end_trace().unwrap();
            let streams = weight_stream::built() - before;
            assert_eq!(streams, if stream { 3 } else { 0 });
            let pruned = s.last_barrier_prune().unwrap().unwrap();
            println!("PRUNED streams {stream}: {:?} ops", pruned.ops);
            assert!(pruned.ops[1] < pruned.ops[0], "{pruned:?}");
            for _ in 0..REPLAYS {
                s.replay(id).unwrap();
            }
            s.sync().unwrap();
            let got = outs.each_ref().map(|t| s.download(t).unwrap());
            s.release_trace(id).unwrap();
            for t in outs {
                s.free(t).unwrap();
            }
            got
        };
        let (want, got) = (traced(false), traced(true));
        for (i, (want, got)) in want.iter().zip(&got).enumerate() {
            let differ = want
                .iter()
                .zip(got)
                .filter(|(x, y)| x.to_bits() != y.to_bits());
            assert_eq!(differ.count(), 0, "op {i}, of {}", want.len());
        }
        zeroed(s);
    });
}

/// The bounds' arms (`weight_stream::Probe`, `silicon_probe_weight_stream`) run to their end and leave
/// no credit behind. Those that leave out a sender's work take something out: their product is not the
/// stream's. Those that cut a chunk's kernel, put empty batches between or leave a setup out keep its
/// bits. With none, it is the stream's again.
#[test]
fn a_stream_with_work_left_out_still_ends() {
    use weight_stream::Probe;
    let none = Probe::default();
    let free = Probe {
        no_read: true,
        no_data: true,
        ..none
    };
    let half = Probe {
        alternate: true,
        ..free
    };
    let read = Probe {
        no_read: true,
        ..none
    };
    let data = Probe {
        no_data: true,
        ..none
    };
    let empty = Probe { empty: 2, ..none };
    let cut = Probe { cut: true, ..none };
    let no_setup = Probe {
        no_setup: true,
        ..none
    };
    let all = Probe {
        empty: 1,
        no_setup: true,
        ..cut
    };
    let no_strip = Probe {
        no_strip: true,
        ..none
    };
    let one_tile = Probe {
        one_tile: true,
        ..none
    };
    let kernel = Probe {
        no_strip: true,
        ..read
    };
    let wrong = [
        (Feed::Stream, no_strip),
        (Feed::Own, kernel),
        (Feed::Stream, one_tile),
        (Feed::Stream, read),
        (Feed::Stream, data),
        (Feed::Stream, half),
        (Feed::Stream, free),
        (Feed::Own, read),
    ];
    let right = [empty, cut, no_setup, all, none];
    let arms = wrong.map(|(f, p)| (f, p, false));
    let arms = arms
        .into_iter()
        .chain(right.map(|p| (Feed::Stream, p, true)));
    let arms: Vec<_> = arms.collect();
    with_session(TileChoice::Rect { rows: 2, cols: 4 }, |s| {
        s.set_column_weights(true).unwrap();
        for (tiles, shape, _) in CASES.into_iter().filter(|c| c.2 == Feed::Stream) {
            let (a, b) = operands(s, tiles, TileFormat::BFP8);
            let mut run = |feed: Feed, p: Probe| {
                weight_stream::probe(p);
                let product = Streamed {
                    a: &a,
                    b: &b,
                    shape,
                    feed,
                    fidelity: Fidelity::HiFi2,
                    out: Elem::F32.into(),
                };
                let c = s
                    .matmul_weight_stream(product, BUDGET * 40)
                    .unwrap_or_else(|e| panic!("{tiles:?} {shape:?} {feed:?} {p:?}: {e}"));
                let v = s.download(&c).unwrap();
                s.free(c).unwrap();
                zeroed(s);
                v.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            let want = run(Feed::Stream, none);
            for &(feed, p, same) in &arms {
                // A chunk of one tile has no other to leave out.
                let same = same || (p.one_tile && shape.kq == 1);
                let got = run(feed, p) == want;
                assert_eq!(got, same, "{tiles:?} {shape:?} {feed:?} {p:?}");
            }
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
    });
}
