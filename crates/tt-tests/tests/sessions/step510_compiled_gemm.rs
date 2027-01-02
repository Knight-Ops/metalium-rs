//! Programs compiled whole (`tt_kernels::compiled`), on the large dense product's generator.
//!
//! The claim: a compiled product has the blocked product's bits at the same fidelity, run and replayed, over
//! values whose sums round, signed zeros, subnormals, infinities and NaNs, and ragged strips and chunks;
//! and a program that would wait for ever, jam the NoC or write what it does not declare is refused with
//! nothing of it run, the session as good as before. The negative controls: two strips swapped and one
//! chunk read from elsewhere, which no check can know to be wrong, change the product.
//!
//! [`the_products_of_the_plan`] holds the large products to the same bits on a card, and times them.

use tt_kernels::compiled::{CompiledError, CompiledProgram, Forgery, Gemm, Rotated};
use tt_kernels::matmul::weight_stream::Shape;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Operand, TensorError};
use tt_tests::backend::with_session;
use tt_tests::harness::BUDGET;
use tt_tests::kept::runs_again;

const UNITS: TileChoice = TileChoice::Rect { rows: 3, cols: 4 };
/// `[m, k, n]` tiles whose cuts leave units of [`UNITS`] to send, with a last strip, chunk and subblock short of a whole one.
const CASES: [([usize; 3], Shape); 2] = [
    (
        [7, 14, 23],
        Shape {
            rows: 2,
            kq: 2,
            parts: 2,
            groups: 1,
            ring: 4,
        },
    ),
    (
        [4, 11, 10],
        Shape {
            rows: 1,
            kq: 2,
            parts: 2,
            groups: 1,
            ring: 3,
        },
    ),
];

/// Values whose sums round, the special ones sprinkled in where asked.
fn values(n: usize, seed: usize, special: bool) -> Vec<f32> {
    const SPECIAL: [f32; 8] = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x007f_ffff),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
    ];
    let mut v: Vec<f32> = (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0 + ((i * 7 + seed) % 5) as f32 * 1e-3)
        .collect();
    for (i, s) in SPECIAL.into_iter().enumerate().filter(|_| special) {
        v[(i * 977 + seed * 31) % n] = s;
    }
    v
}

fn operands<T: tt_device::Transport>(
    s: &mut Session<T>,
    [m, k, n]: [usize; 3],
    special: bool,
) -> [DramTensor; 2] {
    [(m, k, 3), (k, n, 5)].map(|(r, c, seed)| {
        let v = values(r * c * 1024, seed, special);
        s.upload(&v, r * 32, c * 32).unwrap()
    })
}

/// `t`'s values, packed as FP32 or BF16.
fn downloaded<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<f32> {
    let Some(t) = t.as_bf16() else {
        return s.download(t).unwrap();
    };
    let wide = s.bf16_to_f32(&t).unwrap();
    let values = s.download(&wide).unwrap();
    s.free(wide).unwrap();
    values
}

fn differ(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    let bits = |(x, y): &(&f32, &f32)| x.to_bits() != y.to_bits();
    a.iter().zip(b).filter(bits).count()
}

#[test]
fn a_compiled_product_has_the_blocked_products_bits() {
    with_session(UNITS, |s| {
        for (tiles, cut) in CASES {
            for (special, fidelity) in [(false, Fidelity::HiFi2), (true, Fidelity::HiFi4)] {
                let [a, b] = operands(s, tiles, special);
                let route = (SrcRoute::Tf32FromFp32, fidelity);
                let want = s.matmul_dram_as(&a, &b, route, BUDGET * 40, Elem::F32);
                let want = want.unwrap();
                for cut in [Some(cut), None] {
                    let gemm = Gemm {
                        a: &a,
                        b: &b,
                        fidelity,
                        out: Elem::F32,
                        cut,
                    };
                    let got = runs_again(s, "compiled", |s| {
                        let program = s.compile_gemm(&gemm).unwrap();
                        s.submit_compiled(program, BUDGET * 40).unwrap()
                    });
                    let [g, w] = [&got, &want].map(|t| s.download(t).unwrap());
                    assert_eq!(differ(&g, &w), 0, "{tiles:?} {cut:?} {fidelity:?}");
                    s.free(got).unwrap();
                }
                for t in [a, b, want] {
                    s.free(t).unwrap();
                }
            }
        }
    });
}

/// Small integers, whose products' sums are exact however a schedule adds them.
fn integers(n: usize, seed: usize) -> Vec<f32> {
    let of = |i: usize| ((i * 31 + seed * 7 + i / 32 * 5) % 9) as f32 - 4.0;
    (0..n).map(of).collect()
}

/// A sum as the packer rounds it to BF16: to nearest, ties away from zero.
fn ties_away(v: f32) -> f32 {
    f32::from_bits((v.to_bits() + 0x8000) & 0xffff_0000)
}

/// The product passed round the grid: every sum exact, over ragged strips, chunks and columns, `A` of its three
/// formats, `B` of its own column layouts and as it lies or transposed, and as many lists as K needs; replayed too.
#[test]
fn a_rotated_product_is_exact() {
    use tt_kernels::bfp::BfpFormat;
    use tt_kernels::matmul::Out;
    use tt_kernels::tensor::Pad;
    with_session(UNITS, |s| {
        // ttsim refuses the pack of BF16: there the same rounded values are packed as FP32.
        let bf16 = match cfg!(feature = "silicon") {
            true => Out::Bf16,
            false => Out::Bf16AsFp32,
        };
        let mut cases = vec![
            ([7, 14, 23], true, false, 0, None, Out::Fp32),
            ([4, 11, 10], false, false, 0, Some(2), Out::Fp32),
            ([3, 61, 9], true, false, 0, Some(9), Out::Fp32),
            // Blocks of 64 tiles, as far as the packer's counters reach, then of 88 and 136.
            ([24, 7, 32], true, false, 0, None, Out::Fp32),
            ([33, 7, 32], true, false, 0, None, Out::Fp32),
            ([51, 3, 30], true, false, 0, None, bf16),
            ([7, 14, 23], true, false, 0, None, bf16),
            ([3, 61, 9], true, false, 0, Some(9), bf16),
            // By column, as a weight of a whole number of channels' columns is laid, and interleaved.
            ([7, 16, 23], true, true, 0, None, Out::Fp32),
            ([7, 14, 23], true, true, 9, None, bf16),
            ([4, 11, 10], false, true, 5, Some(2), Out::Fp32),
            ([3, 61, 9], true, true, 0, Some(9), Out::Fp32),
            // Ten columns: the integers of nine repeat from tile to tile along K, and the control would not show.
            ([3, 64, 10], true, true, 0, Some(9), bf16),
        ];
        if cfg!(feature = "silicon") {
            // The packer's own rounding, which ttsim refuses (`ttsim-divergence.md`).
            cases.push(([7, 14, 23], true, false, 0, None, Out::Bf16TiesAway));
            cases.push(([3, 61, 9], true, false, 0, Some(9), Out::Bf16TiesAway));
        }
        // The sums that the two roundings take to different values.
        let mut ties = 0;
        // Also with `A` in BFP8.
        let cases = cases.into_iter().map(|case| (case, false));
        let cases = cases.chain([(([7, 14, 23], true, false, 0, None, Out::Fp32), true)]);
        // `short` datums off each side: a dimension ragged within its last tile.
        for (([m, k, n], packed, transposed, short, groups, out), a_bfp8) in cases {
            let [rows, inner, cols] = [m, k, n].map(|d| d * 32 - short);
            let (mut av, bv) = (integers(rows * inner, 1), integers(inner * cols, 2));
            if out != Out::Fp32 {
                // Still exact in six bits, and the sums of its products past BF16's eight.
                av.iter_mut().for_each(|v| *v = (*v + 4.0) * 7.0 + 1.0);
            }
            let bf16 =
                |v: &[f32]| -> Vec<u16> { v.iter().map(|v| (v.to_bits() >> 16) as u16).collect() };
            // `B` as it is stored: its transpose where the product reads it so.
            let (stored, side) = match transposed {
                true => {
                    let turned = (0..cols).flat_map(|j| (0..inner).map(move |k| k * cols + j));
                    let turned: Vec<f32> = turned.map(|at| bv[at]).collect();
                    (turned, [cols, inner])
                }
                false => (bv.clone(), [inner, cols]),
            };
            let (a, b) = match packed {
                true => {
                    let format = BfpFormat::of(tt_isa::format::TileFormat::BFP8).unwrap();
                    let a = if a_bfp8 {
                        s.upload_bfp(&av, rows, inner, format).unwrap()
                    } else {
                        let a = s.upload_bf16(&bf16(&av), rows, inner).unwrap();
                        DramTensor::from_bf16(a, Pad::Zero)
                    };
                    (a, s.upload_bfp(&stored, side[0], side[1], format).unwrap())
                }
                false => (
                    s.upload(&av, rows, inner).unwrap(),
                    s.upload(&stored, side[0], side[1]).unwrap(),
                ),
            };
            let mut want = vec![0f32; rows * cols];
            for (out, a) in want.chunks_exact_mut(cols).zip(av.chunks_exact(inner)) {
                for (a, b) in a.iter().zip(bv.chunks_exact(cols)) {
                    out.iter_mut().zip(b).for_each(|(out, b)| *out += a * b);
                }
            }
            if out != Out::Fp32 {
                // The sums are exact until their one rounding, and many of them are not BF16.
                let rounded: Vec<f32> = want
                    .iter()
                    .map(|&v| match out {
                        Out::Bf16TiesAway => ties_away(v),
                        _ => tt_tests::tp::bf16_rounded(v),
                    })
                    .collect();
                assert!(differ(&rounded, &want) > 0);
                let other = want.iter().filter(|&&v| {
                    ties_away(v).to_bits() != tt_tests::tp::bf16_rounded(v).to_bits()
                });
                ties += other.count();
                want = rounded;
            }
            let product = Rotated {
                a: &a,
                b: Operand::new(&b, transposed),
                fidelity: Fidelity::HiFi2,
                out,
                groups,
            };
            let got = runs_again(s, "rotated", |s| {
                let program = s.compile_rotated(&product).unwrap();
                s.submit_compiled(program, BUDGET * 40).unwrap()
            });
            let values = downloaded(s, &got);
            assert_eq!(
                differ(&values, &want),
                0,
                "[{m}, {k}, {n}] {groups:?} {out:?}, transposed {transposed}"
            );
            if transposed {
                // The control: its tiles where they belong, each as it is stored.
                let without = tt_kernels::compiled::Without {
                    turn: true,
                    ..Default::default()
                };
                tt_kernels::compiled::probe_without(without);
                let program = s.compile_rotated(&product).unwrap();
                tt_kernels::compiled::probe_without(Default::default());
                let wrong = s.submit_compiled(program, BUDGET * 40).unwrap();
                let values = downloaded(s, &wrong);
                assert!(
                    differ(&values, &want) > 0,
                    "[{m}, {k}, {n}]: right without the turn"
                );
                s.free(wrong).unwrap();
            }
            // The control: a slice of `B` read to another's place.
            let mut program = s.compile_rotated(&product).unwrap();
            assert!(program.forge(Forgery::WrongStride));
            let wrong = s.submit_compiled(program, BUDGET * 40).unwrap();
            let values = downloaded(s, &wrong);
            assert!(
                differ(&values, &want) > 0,
                "[{m}, {k}, {n}]: the control is right"
            );
            for t in [a, b, got, wrong] {
                s.free(t).unwrap();
            }
        }
        assert!(ties > 0, "no sum tells the two roundings apart");
    });
}

#[test]
fn a_program_made_wrong_is_refused_or_changes_the_product() {
    with_session(UNITS, |s| {
        let (tiles, cut) = CASES[0];
        let [a, b] = operands(s, tiles, false);
        let (a, b, fidelity) = (&a, &b, Fidelity::HiFi2);
        each_forgery(s, &[Forgery::SwappedStrips, Forgery::WrongStride], |s| {
            let (out, cut) = (Elem::F32, Some(cut));
            s.compile_gemm(&Gemm {
                a,
                b,
                fidelity,
                out,
                cut,
            })
        });
        each_forgery(s, &[Forgery::WrongStride], |s| {
            let (out, groups) = (tt_kernels::matmul::Out::Fp32, None);
            s.compile_rotated(&Rotated {
                a,
                b: b.into(),
                fidelity,
                out,
                groups,
            })
        });
    });
}

/// The program broken in each of the `unseen` ways, which no check can know, gives another product; in any
/// other way it is refused by its own check, and the session is as good as before.
fn each_forgery<T: tt_device::Transport>(
    s: &mut Session<T>,
    unseen: &[Forgery],
    compile: impl Fn(&mut Session<T>) -> Result<CompiledProgram, TensorError>,
) {
    let mut run = |how: Option<Forgery>| {
        let mut program = compile(s).unwrap();
        if let Some(how) = how {
            assert!(program.forge(how), "{how:?}: nothing to break");
        }
        let c = s.submit_compiled(program, BUDGET * 40)?;
        let v = s.download(&c).unwrap();
        s.free(c).unwrap();
        Ok(v)
    };
    let right = run(None).unwrap();
    for &how in unseen {
        let wrong = run(Some(how)).unwrap();
        let differ = differ(&right, &wrong);
        println!("{how:?}: {differ} of {} values", right.len());
        assert!(differ > 0, "{how:?} left the product as it was");
    }
    for how in [
        Forgery::DroppedCredit,
        Forgery::KeptCount,
        Forgery::StrayMulticast,
        Forgery::UndeclaredResult,
    ] {
        let Err(TensorError::Compiled(why)) = run(Some(how)) else {
            panic!("{how:?} was not refused");
        };
        println!("{how:?}: {why}");
        assert!(match how {
            Forgery::DroppedCredit => matches!(why, CompiledError::Stalls { .. }),
            Forgery::KeptCount => matches!(why, CompiledError::Uncleared { .. }),
            Forgery::StrayMulticast => matches!(why, CompiledError::Stranger { .. }),
            _ => matches!(why, CompiledError::Undeclared { writes: true, .. }),
        });
    }
    assert_eq!(differ(&right, &run(None).unwrap()), 0);
}

/// What `TT_GEMM_WITHOUT=1` leaves out of a rotated product's traffic, a case at a time.
#[cfg(feature = "silicon")]
fn arms() -> [(&'static str, tt_kernels::compiled::Without); 21] {
    let none = tt_kernels::compiled::Without::default();
    let all = tt_kernels::compiled::Without {
        a_reads: true,
        b_reads: true,
        pieces: true,
        multicasts: true,
        passes: true,
        result: true,
        ..none
    };
    [
        (
            "A's reads",
            tt_kernels::compiled::Without {
                a_reads: true,
                ..none
            },
        ),
        (
            "B's reads",
            tt_kernels::compiled::Without {
                b_reads: true,
                ..none
            },
        ),
        (
            "the pieces' bytes",
            tt_kernels::compiled::Without {
                pieces: true,
                ..none
            },
        ),
        (
            "the multicasts' bytes",
            tt_kernels::compiled::Without {
                multicasts: true,
                ..none
            },
        ),
        (
            "the passes' bytes",
            tt_kernels::compiled::Without {
                passes: true,
                ..none
            },
        ),
        (
            "the result",
            tt_kernels::compiled::Without {
                result: true,
                ..none
            },
        ),
        (
            "any reads",
            tt_kernels::compiled::Without {
                a_reads: true,
                b_reads: true,
                ..none
            },
        ),
        (
            "any bytes between units",
            tt_kernels::compiled::Without {
                pieces: true,
                multicasts: true,
                passes: true,
                ..none
            },
        ),
        ("anything", all),
        (
            "overlap",
            tt_kernels::compiled::Without {
                overlap: true,
                ..none
            },
        ),
        (
            "anything, 2 times",
            tt_kernels::compiled::Without { repeats: 1, ..all },
        ),
        (
            "anything, 3 times",
            tt_kernels::compiled::Without { repeats: 2, ..all },
        ),
        (
            "anything, 4 times",
            tt_kernels::compiled::Without { repeats: 3, ..all },
        ),
        (
            "anything, 6 times",
            tt_kernels::compiled::Without { repeats: 5, ..all },
        ),
        (
            "anything, nor overlap",
            tt_kernels::compiled::Without {
                overlap: true,
                ..all
            },
        ),
        (
            "nothing, a list more",
            tt_kernels::compiled::Without {
                more_lists: 1,
                ..none
            },
        ),
        (
            "nothing, four lists more",
            tt_kernels::compiled::Without {
                more_lists: 4,
                ..none
            },
        ),
        (
            "reads, nor bytes between units",
            tt_kernels::compiled::Without {
                result: false,
                ..all
            },
        ),
        (
            "reads, nor the result",
            tt_kernels::compiled::Without {
                a_reads: true,
                b_reads: true,
                result: true,
                ..none
            },
        ),
        (
            "bytes between units, nor the result",
            tt_kernels::compiled::Without {
                a_reads: false,
                b_reads: false,
                ..all
            },
        ),
        (
            "pieces and multicasts",
            tt_kernels::compiled::Without {
                pieces: true,
                multicasts: true,
                ..none
            },
        ),
    ]
}

/// The large products of `docs/plans/compiled-programs.md`, section 1.3, compiled and as the session
/// chooses: the same bits, a replay's too, and both times.
///
/// `TT_GEMM`: `m,k,n:<auto|rotated[,groups]|rows,kq,parts,groups,ring>[/...];...`, `m,k,n` in elements.
/// `TT_GEMM_A`: `bf16`, `bfp8` or `fp32`; `TT_GEMM_B`: `bf16` or `bfp8`, and with `TT_GEMM_TURNED=1` the product reads it
/// transposed (rotated cuts only); `TT_GEMM_FIDELITY`: `lofi`, `hifi2` or `hifi4`.
/// `TT_GEMM_OUT`: `fp32` or `bf16`, what a rotated product is written as.
/// `TT_GEMM_BASE=0` leaves the session's own out of the times.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "a bench: cargo xtask bench --filter step510_compiled_gemm::the_products_of_the_plan"]
fn the_products_of_the_plan() {
    use tt_isa::format::TileFormat;
    use tt_kernels::bfp::BfpFormat;
    use tt_kernels::tensor::Pad;
    use tt_tests::{bench::trace_slope_us, data::unit_floats};
    let env = |name, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let numbers = |v: &str| -> Vec<usize> { v.split(',').map(|x| x.parse().unwrap()).collect() };
    let cases = env("TT_GEMM", "2048,8192,2048:auto;2048,2048,16384:auto");
    let (a_format, stored) = (env("TT_GEMM_A", "bf16"), env("TT_GEMM_B", "bfp8"));
    let turned = env("TT_GEMM_TURNED", "0") == "1";
    let fidelity = match &env("TT_GEMM_FIDELITY", "lofi")[..] {
        "lofi" => Fidelity::Lo,
        "hifi2" => Fidelity::HiFi2,
        "hifi4" => Fidelity::HiFi4,
        other => panic!("TT_GEMM_FIDELITY: lofi, hifi2 or hifi4, not {other}"),
    };
    with_session(TileChoice::All, |s| {
        s.set_batching(true).unwrap();
        // The copies timed do not depend on each other: a model's product follows what made its operands.
        s.set_barrier_prune(false);
        for case in cases.split(';') {
            let (dims, cuts) = case.split_once(':').unwrap();
            let [m, k, n] = numbers(dims)[..] else {
                panic!("m,k,n")
            };
            let bf16 = |v: Vec<f32>| -> Vec<u16> {
                v.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
            };
            let values = unit_floats(11, m * k);
            let a = match &a_format[..] {
                "bfp8" => {
                    let format = BfpFormat::of(TileFormat::BFP8).unwrap();
                    s.upload_bfp(&values, m, k, format).unwrap()
                }
                "bf16" => {
                    DramTensor::from_bf16(s.upload_bf16(&bf16(values), m, k).unwrap(), Pad::Zero)
                }
                "fp32" => s.upload(&values, m, k).unwrap(),
                other => panic!("TT_GEMM_A: bf16, bfp8 or fp32, not {other}"),
            };
            let weight = unit_floats(13, k * n);
            let (rows, cols) = if turned { (n, k) } else { (k, n) };
            let b = match BfpFormat::of(TileFormat::BFP8).filter(|_| stored == "bfp8") {
                Some(format) => s.upload_bfp(&weight, rows, cols, format).unwrap(),
                None => s.upload_bf16_weight(&bf16(weight), rows, cols).unwrap(),
            };
            let report = |what: &str, us: f64| {
                let tflops = 2.0 * (m * k * n) as f64 / us / 1e6;
                let turn = if turned { " turned" } else { "" };
                println!("MEASURE gemm [{m},{k}]@[{k},{n}] {a_format} x {stored}{turn} {fidelity:?} {what}: {us:.1} us, {tflops:.1} TFLOPS");
            };
            let chosen = |s: &mut Session<tt_kmd::Kmd>| {
                let route = (SrcRoute::Tf32FromFp32, fidelity);
                let b = Operand::new(&b, turned);
                s.matmul_dram_as(&a, b, route, BUDGET, Elem::BF16).unwrap()
            };
            let c = chosen(s);
            let want = downloaded(s, &c);
            s.free(c).unwrap();
            if env("TT_GEMM_BASE", "1") == "1" {
                let us = trace_slope_us(s, 3, 2, 7, |s| {
                    let c = chosen(s);
                    s.free(c).unwrap();
                });
                report("the session's", us);
            }
            for cut in cuts.split('/') {
                // `rotated` or `rotated,<groups>`: its sums are rounded a chunk at a time.
                if let Some(groups) = cut.strip_prefix("rotated") {
                    // With `apart` after that, each step's kernel waits for the one before.
                    let apart = groups.ends_with(",apart");
                    // With `quiet`, nothing is read, sent or written: what the kernels take alone.
                    let quiet = groups.ends_with(",quiet");
                    let groups = groups.trim_end_matches(",apart").trim_end_matches(",quiet");
                    tt_kernels::compiled::probe_without(tt_kernels::compiled::Without {
                        overlap: apart,
                        ..Default::default()
                    });
                    let groups = groups.strip_prefix(',').map(|g| g.parse().unwrap());
                    let product = Rotated {
                        a: &a,
                        b: Operand::new(&b, turned),
                        fidelity,
                        out: match &env("TT_GEMM_OUT", "fp32")[..] {
                            "fp32" => tt_kernels::matmul::Out::Fp32,
                            "bf16" => tt_kernels::matmul::Out::Bf16,
                            "bf16away" => tt_kernels::matmul::Out::Bf16TiesAway,
                            other => panic!("TT_GEMM_OUT: fp32 or bf16, not {other}"),
                        },
                        groups,
                    };
                    let run = |s: &mut Session<tt_kmd::Kmd>| {
                        let program = s.compile_rotated(&product).unwrap();
                        s.submit_compiled(program, BUDGET).unwrap()
                    };
                    let got = runs_again(s, "rotated", run);
                    let v = downloaded(s, &got);
                    s.free(got).unwrap();
                    let dot = |x: &[f32], y: &[f32]| -> f64 {
                        x.iter()
                            .zip(y)
                            .map(|(x, y)| f64::from(*x) * f64::from(*y))
                            .sum()
                    };
                    let error: f64 = (v.iter().zip(&want))
                        .map(|(x, y)| f64::from(x - y).powi(2))
                        .sum();
                    let relative = (error / dot(&want, &want)).sqrt();
                    if relative >= 0.02 {
                        // Which units' blocks are wrong: their share of the error, a grid row a line.
                        let (rows, cols) = (want.len() / n, n);
                        let part = |tiles: usize, parts: usize, at: usize| {
                            (0..parts)
                                .find(|&p| at / 32 < tiles * (p + 1) / parts)
                                .unwrap()
                        };
                        let mut off = vec![[0f64; 12]; 10];
                        for (k, (x, y)) in v.iter().zip(&want).enumerate() {
                            let (r, c) = (k / cols, k % cols);
                            off[part(rows / 32, 10, r)][part(cols / 32, 12, c)] +=
                                f64::from(x - y).powi(2) / error;
                        }
                        for row in off {
                            println!(
                                "MEASURE off {}",
                                row.map(|x| format!("{:5.1}", 100.0 * x)).join(" ")
                            );
                        }
                    }
                    assert!(relative < 0.02, "{cut}: {relative} off the session's");
                    let us = trace_slope_us(s, 3, 2, 7, |s| {
                        let c = run(s);
                        s.free(c).unwrap();
                    });
                    report(
                        &format!("{cut}, {} ({relative:.1e} off)", env("TT_GEMM_OUT", "fp32")),
                        us,
                    );
                    #[cfg(feature = "profile")]
                    {
                        if quiet {
                            tt_kernels::compiled::probe_without(arms()[8].1);
                        }
                        let set = std::env::var("TT_PROFILE_COUNTERS").ok();
                        let set = set.map(|set| set.parse().unwrap());
                        tt_tests::pipeline_meter::pipeline_counted(s, cut, set, &[], 0, run);
                    }
                    if quiet {
                        tt_kernels::compiled::probe_without(arms()[8].1);
                        let us = trace_slope_us(s, 3, 2, 5, |s| {
                            let c = run(s);
                            s.free(c).unwrap();
                        });
                        report(cut, us);
                    }
                    if env("TT_GEMM_WITHOUT", "0") == "1" {
                        for (what, without) in arms() {
                            tt_kernels::compiled::probe_without(without);
                            let us = trace_slope_us(s, 3, 2, 5, |s| {
                                let c = run(s);
                                s.free(c).unwrap();
                            });
                            report(&format!("{cut}, without {what}"), us);
                        }
                        tt_kernels::compiled::probe_without(Default::default());
                    }
                    continue;
                }
                let cut = (cut != "auto").then(|| {
                    let [rows, kq, parts, groups, ring] = numbers(cut)[..] else {
                        panic!("rows,kq,parts,groups,ring")
                    };
                    Shape {
                        rows,
                        kq,
                        parts,
                        groups,
                        ring,
                    }
                });
                let gemm = Gemm {
                    a: &a,
                    b: &b,
                    fidelity,
                    out: Elem::BF16,
                    cut,
                };
                let run = |s: &mut Session<tt_kmd::Kmd>| {
                    let program = s.compile_gemm(&gemm)?;
                    s.submit_compiled(program, BUDGET)
                };
                if let Err(e) = s.compile_gemm(&gemm) {
                    println!("MEASURE gemm [{m},{k}]@[{k},{n}] {cut:?}: refused: {e}");
                    continue;
                }
                let got = runs_again(s, "compiled", |s| run(s).unwrap());
                let differ = differ(&downloaded(s, &got), &want);
                assert_eq!(differ, 0, "{cut:?}");
                s.free(got).unwrap();
                let us = trace_slope_us(s, 3, 2, 7, |s| {
                    let c = run(s).unwrap();
                    s.free(c).unwrap();
                });
                report(&format!("compiled {cut:?}"), us);
            }
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
    });
}
