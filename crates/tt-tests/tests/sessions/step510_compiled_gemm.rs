//! Programs compiled whole (`tt_kernels::compiled`), on the large dense product's generator.
//!
//! The claim: a compiled product has the blocked product's bits at the same fidelity, run and replayed, over
//! values whose sums round, signed zeros, subnormals, infinities and NaNs, and ragged strips and chunks;
//! and a program that would wait for ever, jam the NoC or write what it does not declare is refused with
//! nothing of it run, the session as good as before. The negative controls: two strips swapped and one
//! chunk read from elsewhere, which no check can know to be wrong, change the product.
//!
//! [`the_products_of_the_plan`] holds the large products to the same bits on a card, and times them.

use tt_kernels::compiled::{CompiledError, Forgery, Gemm};
use tt_kernels::matmul::weight_stream::Shape;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, TensorError};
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

#[test]
fn a_program_made_wrong_is_refused_or_changes_the_product() {
    with_session(UNITS, |s| {
        let (tiles, cut) = CASES[0];
        let [a, b] = operands(s, tiles, false);
        let gemm = Gemm {
            a: &a,
            b: &b,
            fidelity: Fidelity::HiFi2,
            out: Elem::F32,
            cut: Some(cut),
        };
        let mut run = |how: Option<Forgery>| {
            let mut program = s.compile_gemm(&gemm).unwrap();
            if let Some(how) = how {
                assert!(program.forge(how), "{how:?}: nothing to break");
            }
            let c = s.submit_compiled(program, BUDGET * 40)?;
            let v = s.download(&c).unwrap();
            s.free(c).unwrap();
            Ok(v)
        };
        let right = run(None).unwrap();
        for how in [Forgery::SwappedStrips, Forgery::WrongStride] {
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
    });
}

/// The large products of `docs/plans/compiled-programs.md`, section 1.3, compiled and as the session
/// chooses: the same bits, a replay's too, and both times.
///
/// `TT_GEMM`: `m,k,n:<auto|rows,kq,parts,groups,ring>[/...];...`, `m,k,n` in elements.
/// `TT_GEMM_B`: `bf16` or `bfp8`; `TT_GEMM_FIDELITY`: `lofi`, `hifi2` or `hifi4`.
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
    let stored = env("TT_GEMM_B", "bfp8");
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
            let a = s.upload_bf16(&bf16(unit_floats(11, m * k)), m, k).unwrap();
            let a = DramTensor::from_bf16(a, Pad::Zero);
            let weight = unit_floats(13, k * n);
            let b = match BfpFormat::of(TileFormat::BFP8).filter(|_| stored == "bfp8") {
                Some(format) => s.upload_bfp(&weight, k, n, format).unwrap(),
                None => s.upload_bf16_weight(&bf16(weight), k, n).unwrap(),
            };
            let report = |what: &str, us: f64| {
                let tflops = 2.0 * (m * k * n) as f64 / us / 1e6;
                println!("MEASURE gemm [{m},{k}]@[{k},{n}] BF16 x {stored} {fidelity:?} {what}: {us:.1} us, {tflops:.1} TFLOPS");
            };
            let chosen = |s: &mut Session<tt_kmd::Kmd>| {
                let route = (SrcRoute::Tf32FromFp32, fidelity);
                s.matmul_dram_as(&a, &b, route, BUDGET, Elem::BF16).unwrap()
            };
            let values = |s: &mut Session<tt_kmd::Kmd>, t: &DramTensor| {
                let f = s.bf16_to_f32(&t.as_bf16().unwrap()).unwrap();
                let v = s.download(&f).unwrap();
                s.free(f).unwrap();
                v
            };
            let c = chosen(s);
            let want = values(s, &c);
            s.free(c).unwrap();
            if env("TT_GEMM_BASE", "1") == "1" {
                let us = trace_slope_us(s, 3, 2, 7, |s| {
                    let c = chosen(s);
                    s.free(c).unwrap();
                });
                report("the session's", us);
            }
            for cut in cuts.split('/') {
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
                let differ = differ(&values(s, &got), &want);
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
