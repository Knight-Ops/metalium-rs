//! T4 step 1 of `docs/plans/tensor-parallelism.md`: column views of one-tile-row tensors
//! ([`DramTensor::cols_view`]) and a product written into one ([`Session::matmul_dram_into`]).
//! A product split along `N` over two cards writes each card's columns into its view of one
//! whole-width tensor, and an exchange fills the other card's view (`step291`'s
//! `an_n_split_product_gathered_into_views_needs_no_join`): the row is whole with no join op.
//!
//! The claims, on one card (ttsim; silicon by `cargo xtask silicon --filter step299`):
//! * two `N` halves of a product, each written into its column view of one tensor, are the whole
//!   product bit for bit: fractions against the whole product on the card (`K` 256 and 1,024: any
//!   change of a column's `K` order would show) and integers against the host's exact product (an
//!   oracle independent of the device); at 32 rows and at a decode step's one row (`K` 1,024:
//!   the packed-`A` path), with the performance contract's operands (a BF16 `A`, a BFP8 `B`) and,
//!   on silicon, its BF16 result;
//! * a half written leaves the other columns as they were (a sentinel) -- the view names its own
//!   tiles only;
//! * the products into views captured in a trace replay with new inputs as fresh runs;
//! * the padding claims: making a view drops its parent's claim to undefined (it may be written),
//!   the view starts with the parent's, and nothing written through a view raises the parent's;
//! * what a view cannot name is refused by name: more than one tile row, columns off a tile, past
//!   the end, a tensor laid by column, a product into a view of another shape or element.
//!
//! Negative control (`a_view_off_by_a_tile_is_caught`): the second half written into the view one
//! tile column early overwrites the first half's last tile, and the comparison catches it.
//! Mutation, run by hand when this was written: `cols_view` ignoring its first column (every view
//! at column 0) fails `two_halves_into_views_are_the_whole_product` and the trace test.

#![allow(clippy::needless_range_loop)]

use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad};
use tt_ttsim::fork_scope;

const ROUTE: SrcRoute = SrcRoute::Tf32FromFp32;
const BUDGET: u64 = 1 << 40;

#[cfg(not(feature = "silicon"))]
type S = Session<tt_ttsim::LibTtsim<'static>>;
#[cfg(feature = "silicon")]
type S = Session<tt_kmd::Kmd>;

fn with_session(f: impl FnOnce(&mut S)) {
    if let Err(e) = fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut s = {
            let sim = Box::leak(Box::new(tt_ttsim::Simulator::open().unwrap()));
            let dev = tt_device::Device::open(sim.transport()).unwrap();
            Session::open(
                dev,
                tt_firmware_images::ROLES,
                TileChoice::Count(4),
                |_, _| Ok(None),
            )
            .unwrap()
        };
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn fractions(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Integers in -2..=2: every product here (`K` <= 1,024, sums under 2^12) is exact in FP32 and
/// TF32's operands.
fn integers(seed: u64, n: usize) -> Vec<f32> {
    fractions(seed, n)
        .into_iter()
        .map(|v| (v * 2.0).round())
        .collect()
}

/// Columns `c0..c0 + w` of a row-major `[rows, cols]` matrix.
fn cols(v: &[f32], cols: usize, c0: usize, w: usize) -> Vec<f32> {
    v.chunks(cols)
        .flat_map(|r| r[c0..c0 + w].iter().copied())
        .collect()
}

fn host_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for kk in 0..k {
                s += f64::from(a[i * k + kk]) * f64::from(b[kk * n + j]);
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// BF16 of `v`, ties-even (the values here are exact in BF16 or rounded once on the host).
fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Where a card's columns end: half of `n`, rounded up to a tile column (the second half takes
/// a ragged last column).
fn split(n: usize) -> usize {
    (n / 2).div_ceil(32) * 32
}

/// The operands of one case: `A` F32 or BF16, `B` F32 or BFP8.
#[derive(Clone, Copy, Debug)]
struct Case {
    m: usize,
    k: usize,
    n: usize,
    /// The performance contract's operands: a BF16 `A`, a BFP8 `B`.
    packed: bool,
}

fn operand_a(s: &mut S, case: Case, a: &[f32]) -> DramTensor {
    if case.packed {
        let b: Vec<u16> = a.iter().map(|&v| bf16(v)).collect();
        DramTensor::from_bf16(s.upload_bf16(&b, case.m, case.k).unwrap(), Pad::Zero)
    } else {
        s.upload(a, case.m, case.k).unwrap()
    }
}

/// `B`'s columns `c0..c0 + w`, as the case stores them.
fn operand_b(s: &mut S, case: Case, b: &[f32], c0: usize, w: usize) -> DramTensor {
    let part = cols(b, case.n, c0, w);
    let t = s.upload(&part, case.k, w).unwrap();
    if case.packed {
        let stored = s.store_bfp(&t, tt_kernels::bfp::BfpFormat::Bfp8).unwrap();
        s.free(t).unwrap();
        stored
    } else {
        t
    }
}

fn product(s: &mut S, a: &DramTensor, b: &DramTensor, out: Elem) -> DramTensor {
    s.matmul_dram_as(a, false, b, false, ROUTE, Fidelity::HiFi4, BUDGET, out)
        .unwrap()
}

fn into(s: &mut S, a: &DramTensor, b: &DramTensor, view: &DramTensor) {
    s.matmul_dram_into(a, false, b, false, ROUTE, Fidelity::HiFi4, BUDGET, view)
        .unwrap()
}

/// Any tensor's datums as bits: a BF16 one's widened to the high half.
fn read(s: &mut S, t: &DramTensor) -> Vec<u32> {
    match t.as_bf16() {
        Some(b) => s
            .download_bf16(&b)
            .unwrap()
            .into_iter()
            .map(|h| u32::from(h) << 16)
            .collect(),
        None => s.download_bits(t).unwrap(),
    }
}

/// The whole product of `case` on the card, and the same product as two `N` halves, each into
/// its view of one tensor (filled with a sentinel first): returns `[whole, joined]` and the
/// joined tensor's bits after the first half alone.
fn whole_and_halves(
    s: &mut S,
    case: Case,
    a: &[f32],
    b: &[f32],
    out: Elem,
) -> ([Vec<u32>; 2], Vec<u32>) {
    let Case { m, n, .. } = case;
    let h = split(n);
    let ta = operand_a(s, case, a);
    let tb = operand_b(s, case, b, 0, n);
    let whole = product(s, &ta, &tb, out);
    let whole_bits = read(s, &whole);
    let sentinel = vec![-7.0f32; m * n];
    let w = s.upload(&sentinel, m, n).unwrap();
    let w = match out {
        Elem::F32 => w,
        _ => {
            let b = s.bf16_from_f32(&w).unwrap();
            s.free(w).unwrap();
            DramTensor::from_bf16(b, Pad::Zero)
        }
    };
    let views = [w.cols_view(0, h).unwrap(), w.cols_view(h, n - h).unwrap()];
    let halves = [operand_b(s, case, b, 0, h), operand_b(s, case, b, h, n - h)];
    into(s, &ta, &halves[0], &views[0]);
    let first = read(s, &w);
    into(s, &ta, &halves[1], &views[1]);
    let joined = read(s, &w);
    for t in [whole, w, ta, tb] {
        s.free(t).unwrap();
    }
    for t in halves {
        s.free(t).unwrap();
    }
    ([whole_bits, joined], first)
}

const CASES: &[Case] = &[
    Case {
        m: 32,
        k: 256,
        n: 128,
        packed: false,
    },
    // A decode step's row over a long `K`: the packed-`A` path (`PACKED_A_K_TILES`).
    Case {
        m: 1,
        k: 1024,
        n: 256,
        packed: false,
    },
    Case {
        m: 1,
        k: 1024,
        n: 256,
        packed: true,
    },
    Case {
        m: 7,
        k: 256,
        n: 100,
        packed: true,
    },
];

#[test]
fn two_halves_into_views_are_the_whole_product() {
    with_session(|s| {
        for (i, &case) in CASES.iter().enumerate() {
            let Case { m, k, n, .. } = case;
            let h = split(n);
            let what = format!("{case:?}");
            // Fractions: against the whole product on the card.
            let (a, b) = (
                fractions(10 + i as u64, m * k),
                fractions(20 + i as u64, k * n),
            );
            let a = if case.packed {
                a.iter()
                    .map(|&v| f32::from_bits(u32::from(bf16(v)) << 16))
                    .collect()
            } else {
                a
            };
            let ([whole, joined], first) = whole_and_halves(s, case, &a, &b, Elem::F32);
            assert_eq!(joined, whole, "{what}: fractions, joined against whole");
            let sentinel = (-7.0f32).to_bits();
            for r in 0..m {
                for c in 0..n {
                    let want = if c < h { whole[r * n + c] } else { sentinel };
                    assert_eq!(
                        first[r * n + c],
                        want,
                        "{what}: after the first half, row {r} column {c}"
                    );
                }
            }
            // Integers: exact, against the host (BFP8 keeps -2..=2 exactly: one exponent group
            // of small integers).
            let (a, b) = (
                integers(30 + i as u64, m * k),
                integers(40 + i as u64, k * n),
            );
            let ([_, joined], _) = whole_and_halves(s, case, &a, &b, Elem::F32);
            assert_eq!(
                joined,
                bits(&host_matmul(&a, &b, m, k, n)),
                "{what}: integers against the host"
            );
        }
        // The performance contract's result: a BF16 row, each output rounded once in `Dst`
        // (silicon only: ttsim packs a BF16 result as FP32, `step270`).
        #[cfg(feature = "silicon")]
        for &case in CASES.iter().filter(|c| c.packed) {
            let Case { m, k, n, .. } = case;
            let a: Vec<f32> = fractions(50, m * k)
                .iter()
                .map(|&v| f32::from_bits(u32::from(bf16(v)) << 16))
                .collect();
            let b = fractions(51, k * n);
            let ([whole, joined], _) = whole_and_halves(s, case, &a, &b, Elem::BF16);
            assert_eq!(joined, whole, "{case:?}: BF16 result, joined against whole");
        }
    });
}

/// The negative control: the second half written one tile column early overwrites the first
/// half's last tile column, and the comparison sees it.
#[test]
fn a_view_off_by_a_tile_is_caught() {
    with_session(|s| {
        let case = CASES[0];
        let Case { m, k, n, .. } = case;
        let h = n / 2;
        let (a, b) = (fractions(60, m * k), fractions(61, k * n));
        let ta = operand_a(s, case, &a);
        let tb = operand_b(s, case, &b, 0, n);
        let whole = product(s, &ta, &tb, Elem::F32);
        let want = read(s, &whole);
        let w = s.upload(&vec![0.0; m * n], m, n).unwrap();
        let halves = [operand_b(s, case, &b, 0, h), operand_b(s, case, &b, h, h)];
        into(s, &ta, &halves[0], &w.cols_view(0, h).unwrap());
        into(s, &ta, &halves[1], &w.cols_view(h - 32, h).unwrap());
        let got = read(s, &w);
        assert_ne!(got, want, "a misplaced half went unseen");
        let wrong: usize = (0..m * n).filter(|&i| got[i] != want[i]).count();
        assert!(
            wrong >= m * 32,
            "a tile column misplaced changes at least its {} datums, saw {wrong}",
            m * 32
        );
    });
}

#[test]
fn products_into_views_replay_in_a_trace() {
    with_session(|s| {
        let case = CASES[1];
        let Case { m, k, n, .. } = case;
        let h = n / 2;
        let b = integers(70, k * n);
        let ta = s.upload(&integers(71, m * k), m, k).unwrap();
        let halves = [operand_b(s, case, &b, 0, h), operand_b(s, case, &b, h, h)];
        let w = s.empty(m, n, Elem::F32).unwrap();
        let views = [w.cols_view(0, h).unwrap(), w.cols_view(h, h).unwrap()];
        s.sync().unwrap();
        s.begin_trace().unwrap();
        for c in 0..2 {
            into(s, &ta, &halves[c], &views[c]);
        }
        // A consumer of the whole row: its sum with itself.
        let add = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let twice = s.eltwise(add, &w, Some(&w)).unwrap();
        let trace = s.end_trace().unwrap();
        for round in 0..3u64 {
            let a = integers(80 + round, m * k);
            s.write(&ta, &a).unwrap();
            s.replay(trace).unwrap();
            let exact = host_matmul(&a, &b, m, k, n);
            assert_eq!(read(s, &w), bits(&exact), "round {round}: the row");
            let doubled: Vec<f32> = exact.iter().map(|v| v * 2.0).collect();
            assert_eq!(
                read(s, &twice),
                bits(&doubled),
                "round {round}: its consumer"
            );
        }
        s.release_trace(trace).unwrap();
    });
}

#[test]
fn padding_claims_and_refusals() {
    with_session(|s| {
        // A ragged row: its padding rows are the claim.
        let w = s.upload(&fractions(90, 640), 1, 640).unwrap();
        assert_eq!(w.pad(), Pad::Zero, "an upload pads with zeros");
        let v = w.cols_view(320, 320).unwrap();
        assert_eq!(
            v.pad(),
            Pad::Zero,
            "the view starts with its parent's claim"
        );
        assert_eq!(
            w.pad(),
            Pad::Undefined,
            "a parent with a view may be written"
        );
        v.set_pad(Pad::Zero);
        assert_eq!(
            w.pad(),
            Pad::Undefined,
            "a view's claim never raises its parent's"
        );
        // The view's values are the parent's columns.
        let got = s.download(&v).unwrap();
        assert_eq!(bits(&got), bits(&cols(&fractions(90, 640), 640, 320, 320)));
        // A ragged last column: a view to the end keeps it.
        let r = s.upload(&fractions(91, 100), 1, 100).unwrap();
        let tail = r.cols_view(64, 36).unwrap();
        assert_eq!(
            bits(&s.download(&tail).unwrap()),
            bits(&cols(&fractions(91, 100), 100, 64, 36))
        );
        // Refusals, by name.
        let tall = s.empty(33, 64, Elem::F32).unwrap();
        assert!(tall.cols_view(0, 32).is_err(), "two tile rows");
        assert!(w.cols_view(16, 32).is_err(), "off a tile column");
        assert!(
            w.cols_view(0, 48).is_err(),
            "ends off a tile column, not at the end"
        );
        assert!(w.cols_view(608, 64).is_err(), "past the end");
        assert!(w.cols_view(0, 0).is_err(), "no columns");
        // A stored weight of one tile row, laid by column (`Session::set_column_weights`).
        let one_row = s.upload(&fractions(94, 32 * 1024), 32, 1024).unwrap();
        let laid = s
            .store_bfp(&one_row, tt_kernels::bfp::BfpFormat::Bfp8)
            .unwrap();
        if laid.placement.layout() == tt_kernels::tensor::Layout::ByColumn {
            assert!(laid.cols_view(0, 512).is_err(), "laid by column");
        }
        // A product into a view of another shape, or another element, is refused.
        let a = s.upload(&fractions(92, 32 * 64), 32, 64).unwrap();
        let b = s.upload(&fractions(93, 64 * 64), 64, 64).unwrap();
        let out = s.empty(32, 128, Elem::F32).unwrap();
        let narrow = out.cols_view(0, 32).unwrap();
        assert!(s
            .matmul_dram_into(
                &a,
                false,
                &b,
                false,
                ROUTE,
                Fidelity::HiFi4,
                BUDGET,
                &narrow
            )
            .is_err());
        let ints = s.empty(32, 128, Elem::I32).unwrap();
        let wrong_elem = ints.cols_view(0, 64).unwrap();
        assert!(s
            .matmul_dram_into(
                &a,
                false,
                &b,
                false,
                ROUTE,
                Fidelity::HiFi4,
                BUDGET,
                &wrong_elem
            )
            .is_err());
        // The right shape and element is taken.
        let right = out.cols_view(64, 64).unwrap();
        s.matmul_dram_into(&a, false, &b, false, ROUTE, Fidelity::HiFi4, BUDGET, &right)
            .unwrap();
        s.sync().unwrap();
    });
}
