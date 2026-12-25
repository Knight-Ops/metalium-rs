//! The fused chunkwise delta rule's solve on the device (`docs/learnings/prefill-prior-art.md` section 1):
//! `tt_kernels::sfpu::solve`, `Y = (I + A)^-1 X` by forward substitution in F32 on the SFPU, one
//! tile pair unpacked to `Dst` rows 0 and 64, run, and packed from row 128 (as `step26_sfpu_isa`).
//!
//! The claims:
//! - **Bit for bit the interpreter's tile**, which is `solve::model`'s (its unit tests): signed
//!   zeros, subnormals, infinities, NaNs and extremes in either operand, and anything at all on
//!   and above `A`'s diagonal, which is not read.
//! - **Within its derived bound of the f64 solve** (`tt_models::delta_bound::unit_lower_solve`:
//!   two roundings of `2^-23` a term, grown by the true `(I + A)^-1`), for `A`s of unrelated and of
//!   alike keys, log decays near 0 and far below it, write strengths 0 and 1, and right-hand sides
//!   of `1e-30` to `1e30`.
//! - **Negative controls.** `a_ij` broadcast from the neighbouring column's lane falls outside the
//!   bound. So does `T X` with `T` the exact inverse and the product the Matrix Unit's
//!   (`tt_tests::matrix_unit::dot`, the card's measured adder): the path this solve replaces.

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileImage};
use tt_kernels::datapath::{
    config_program, pack_tile_from_dst, state_id, thread_config, tile_descriptor,
    tile_unpack_config, unpack_tile_to_dst, OUT, STAGE,
};
use tt_kernels::sfpu::interp::Vector;
use tt_kernels::sfpu::kernel::{A_ROW, B_ROW, OUT_ROW};
use tt_kernels::sfpu::solve;
use tt_models::delta_bound::{unit_lower_solve, wy_operands, Bounded, WyUnits};
use tt_tests::harness::{self, Roles, Run};
use tt_tests::matrix_unit::{dot, MEASURED};

const STAGE_B: u64 = STAGE + tt_isa::dm::TILE_SLOT;
const N: usize = solve::N;

/// Datum `(r, c)`'s index in a tile's face order.
fn at(r: usize, c: usize) -> usize {
    256 * (2 * (r / 16) + c / 16) + 16 * (r % 16) + c % 16
}

/// A row-major `[32, 32]` as a tile's datums.
fn tile(v: &[f64]) -> Vec<u32> {
    let mut t = vec![0u32; N * N];
    for r in 0..N {
        for c in 0..N {
            t[at(r, c)] = (v[r * N + c] as f32).to_bits();
        }
    }
    t
}

/// A tile's datums row-major.
fn rows(t: &[u32]) -> Vec<f64> {
    (0..N * N)
        .map(|i| f64::from(f32::from_bits(t[at(i / N, i % N)])))
        .collect()
}

fn image(datums: &[u32]) -> Vec<u8> {
    let img = TileImage::new(tile_descriptor(), L1Format::Fp32).unwrap();
    let mut b = vec![0u8; img.total_bytes()];
    for (i, d) in datums.iter().enumerate() {
        let at = img.datum_bit_offset(i) / 8;
        b[at..at + 4].copy_from_slice(&d.to_le_bytes());
    }
    b
}

/// `math` between unpacking `x` and `a` to `Dst` rows 0 and 64 and packing rows 128..192.
fn on_device(dev: &mut harness::Dev<'_>, math: &[Instruction], x: &[u32], a: &[u32]) -> Vec<u32> {
    let mut unpack = thread_config();
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, STAGE);
    unpack.extend(config_program(&words));
    unpack.extend(unpack_tile_to_dst(STAGE, A_ROW as _));
    unpack.extend(unpack_tile_to_dst(STAGE_B, B_ROW as _));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    let mut m = vec![state_id()];
    m.extend_from_slice(math);
    m.push(backend::wait_for_sfpu(Before::EVERYTHING).unwrap());
    let mut pack = vec![state_id()];
    pack.extend(pack_tile_from_dst(OUT, OUT_ROW as _));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    let (ix, ia) = (image(x), image(a));
    let sentinel = vec![0xA5u8; 4096];
    let out = harness::run(
        dev,
        &Run::roles(Roles {
            unpack: &unpack,
            math: &m,
            pack: &pack,
        })
        .stage(&[(STAGE, &ix), (STAGE_B, &ia), (OUT, &sentinel)])
        .dump_rows(0)
        .read_back(&[(OUT, 4096)]),
    );
    out.l1[0]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn interpreted(prog: &[Instruction], x: &[u32], a: &[u32]) -> Vec<u32> {
    let mut v = Vector::new();
    v.put_tile(A_ROW as usize, x);
    v.put_tile(B_ROW as usize, a);
    v.run(prog).unwrap();
    v.tile(OUT_ROW as usize).to_vec()
}

/// A deterministic stream of uniforms in `[lo, hi)`, each an F32 value.
fn uniform(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            f64::from((lo + (hi - lo) * ((x >> 40) as f64 / (1u64 << 24) as f64)) as f32)
        })
        .collect()
}

struct Case {
    name: &'static str,
    /// How alike the keys are (0: unrelated).
    mix: f64,
    beta: [f64; 2],
    g: [f64; 2],
    /// The right-hand side's scale.
    scale: f64,
}

const CASES: [Case; 7] = [
    Case {
        name: "unrelated keys",
        mix: 0.0,
        beta: [0.0, 1.0],
        g: [-0.3, 0.0],
        scale: 1.0,
    },
    Case {
        name: "alike keys, write strengths near 1, hardly a decay",
        mix: 0.95,
        beta: [0.9, 1.0],
        g: [-1e-6, 0.0],
        scale: 1.0,
    },
    Case {
        name: "one key again and again, write strength 1, no decay",
        mix: 1.0,
        beta: [1.0, 1.0],
        g: [0.0, 0.0],
        scale: 1.0,
    },
    Case {
        name: "decays that underflow",
        mix: 0.95,
        beta: [0.5, 1.0],
        g: [-60.0, 0.0],
        scale: 1.0,
    },
    Case {
        name: "nothing written",
        mix: 0.5,
        beta: [0.0, 0.0],
        g: [-0.3, 0.0],
        scale: 1.0,
    },
    Case {
        name: "a large right-hand side",
        mix: 0.95,
        beta: [0.9, 1.0],
        g: [-0.1, 0.0],
        scale: 1e30,
    },
    Case {
        name: "a small right-hand side",
        mix: 0.95,
        beta: [0.9, 1.0],
        g: [-0.1, 0.0],
        scale: 1e-30,
    },
];

/// The case's `A` (a block's, from 32 keys of 128, in f64, then F32) and right-hand side.
fn operands(c: &Case, seed: u64) -> (Bounded, Bounded) {
    const KD: usize = 128;
    let shared = uniform(seed + 1, KD, -1.0, 1.0);
    let mut k = uniform(seed + 2, N * KD, -1.0, 1.0);
    for row in k.chunks_mut(KD) {
        row.iter_mut()
            .zip(&shared)
            .for_each(|(a, b)| *a = (1.0 - c.mix) * *a + c.mix * b);
        let n = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        row.iter_mut().for_each(|v| *v /= n);
    }
    let k = Bounded::exact(N, KD, k);
    let g = Bounded::exact(N, 1, uniform(seed + 3, N, c.g[0], c.g[1]));
    let beta = Bounded::exact(N, 1, uniform(seed + 4, N, c.beta[0], c.beta[1]));
    let x = uniform(seed + 5, N * N, -1.0, 1.0)
        .iter()
        .map(|v| f64::from((v * c.scale) as f32))
        .collect();
    let a = wy_operands(&k, &k, &k, &g, &beta, &WyUnits::F64).a;
    // As the card is given it: F32, a subnormal a zero.
    let a = a.v.iter().map(|&v| f64::from(v as f32)).collect();
    (Bounded::exact(N, N, a), Bounded::exact(N, N, x))
}

#[test]
fn the_solve_is_the_interpreter_s_and_within_its_bound() {
    harness::in_device(|dev| {
        let prog = solve::program();
        solve::probe_wrong_lane(true);
        let wrong = solve::program();
        solve::probe_wrong_lane(false);
        for (n, c) in CASES.iter().enumerate() {
            let (a, x) = operands(c, 400 + 10 * n as u64);
            let (ta, tx) = (tile(&a.v), tile(&x.v));
            let got = on_device(dev, &prog, &tx, &ta);
            assert_eq!(
                got,
                interpreted(&prog, &tx, &ta),
                "{}: the interpreter's tile",
                c.name
            );
            let y = unit_lower_solve(&a, &x, WyUnits::CARD.solve);
            let (worst, _) = y.worst_against(&rows(&got));
            let top = y.v.iter().fold(0f64, |m, v| m.max(v.abs()));
            let off = |got: &[f64]| {
                y.v.iter()
                    .zip(got)
                    .fold(0f64, |m, (a, b)| m.max((a - b).abs()))
                    / top
            };
            let largest = y.e.iter().copied().fold(0f64, f64::max) / top;
            println!(
                "MEASURE {}: {worst:.3} of twice the bound, off by {:.2e} of the largest value \
                 (bound {largest:.2e})",
                c.name,
                off(&rows(&got))
            );
            assert!(worst <= 1.0, "{}: {worst} of the bound", c.name);

            // The controls say something only where `A` is not zero.
            if c.beta[1] == 0.0 {
                continue;
            }
            let bad = rows(&on_device(dev, &wrong, &tx, &ta));
            let (w, _) = y.worst_against(&bad);
            assert!(w > 1.0, "{}: the wrong lane passes ({w})", c.name);
            // `T` exact (the solve of the identity in f64), its product the Matrix Unit's.
            let eye = (0..N * N)
                .map(|i| f64::from(u8::from(i / N == i % N)))
                .collect();
            let t = unit_lower_solve(&a, &Bounded::exact(N, N, eye), 0.0);
            let unit: Vec<f64> = (0..N * N)
                .map(|i| {
                    let (r, c) = (i / N, i % N);
                    let row: Vec<f32> = (0..N).map(|j| t.v[r * N + j] as f32).collect();
                    let col: Vec<f32> = (0..N).map(|j| x.v[j * N + c] as f32).collect();
                    f64::from(dot(&row, &col, MEASURED).0)
                })
                .collect();
            let (w, _) = y.worst_against(&unit);
            println!(
                "MEASURE {}: by the Matrix Unit {w:.1} of twice the bound, off by {:.2e}",
                c.name,
                off(&unit)
            );
            assert!(
                w > 1.0,
                "{}: the Matrix Unit's product passes ({w})",
                c.name
            );
        }
    });
}

#[test]
fn special_values_are_the_interpreter_s_bit_for_bit() {
    const SPECIAL: [u32; 14] = [
        0x0000_0000,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_1234,
        0x0000_0001,
        0x8040_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x0080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x4b00_0001,
    ];
    harness::in_device(|dev| {
        let prog = solve::program();
        for (n, &s) in SPECIAL.iter().enumerate() {
            let (a, x) = operands(&CASES[0], 700 + 10 * n as u64);
            let (mut ta, mut tx) = (tile(&a.v), tile(&x.v));
            // Anything on and above the diagonal: not read.
            for r in 0..N {
                for c in r..N {
                    ta[at(r, c)] = SPECIAL[(r + c + n) % SPECIAL.len()];
                }
            }
            tx[at(0, 3)] = s;
            tx[at(9, 5)] = s;
            tx[at(30, 31)] = s;
            ta[at(22, 13)] = s;
            let got = on_device(dev, &prog, &tx, &ta);
            let want = interpreted(&prog, &tx, &ta);
            let nan = |b: u32| f32::from_bits(b).is_nan();
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    g == w || (nan(*g) && nan(*w)),
                    "{s:#010x}, datum {i}: {g:#010x} for {w:#010x}"
                );
            }
        }
    });
}
