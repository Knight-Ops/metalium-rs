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
//! * one product whose columns go to several runs of a wider tensor
//!   ([`Session::matmul_dram_into_runs`], T4 item 13a) is the product bit for bit there, in any run
//!   order, a ragged last run too, the other columns untouched; runs it cannot write are refused;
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

/// T4 item 13a: one product whose columns go to several runs of a wider tensor
/// (`Session::matmul_dram_into_runs`), as a card of a split writes its `[q_c | k_c | v_c]` into the
/// whole-width result: the product's columns `32..64` at 0, `0..32` at 64 and `64..n` at 128 to
/// the end (ragged where `n` is), the rest a sentinel. Every case, fractions against the whole
/// product on the card and integers against the host; on silicon a BF16 result too. Refused by
/// name: runs that are not the product's columns, share a tile column, start off one, or end off
/// one before the tensor's end, and a tensor of two tile rows.
#[test]
fn a_product_into_runs_of_columns_is_the_product() {
    with_session(|s| {
        let mut elems = vec![Elem::F32];
        if cfg!(feature = "silicon") {
            elems.push(Elem::BF16);
        }
        for (i, &case) in CASES.iter().enumerate() {
            let Case { m, k, n, .. } = case;
            let w = n + 64;
            let runs = [(64, 32), (0, 32), (128, n - 64)];
            // The product's column each of the tensor's columns holds.
            let source = |c: usize| match c {
                0..32 => Some(c + 32),
                64..96 => Some(c - 64),
                c if c >= 128 => Some(c - 64),
                _ => None,
            };
            for out in elems
                .iter()
                .copied()
                .filter(|&e| e == Elem::F32 || case.packed)
            {
                for exact in [false, true] {
                    let what = format!("{case:?}, {out:?}, exact {exact}");
                    let seed = 100 + 10 * i as u64 + u64::from(exact);
                    let (a, b) = match exact {
                        false => (fractions(seed, m * k), fractions(seed + 5, k * n)),
                        true => (integers(seed, m * k), integers(seed + 5, k * n)),
                    };
                    let a: Vec<f32> = match case.packed {
                        true => a
                            .iter()
                            .map(|&v| f32::from_bits(u32::from(bf16(v)) << 16))
                            .collect(),
                        false => a,
                    };
                    let ta = operand_a(s, case, &a);
                    let tb = operand_b(s, case, &b, 0, n);
                    let whole = product(s, &ta, &tb, out);
                    let want = match exact {
                        true => bits(&host_matmul(&a, &b, m, k, n)),
                        false => read(s, &whole),
                    };
                    let t = s.upload(&vec![-7.0f32; m * w], m, w).unwrap();
                    let t = match out {
                        Elem::F32 => t,
                        _ => {
                            let b = s.bf16_from_f32(&t).unwrap();
                            s.free(t).unwrap();
                            DramTensor::from_bf16(b, Pad::Zero)
                        }
                    };
                    s.matmul_dram_into_runs(
                        &ta,
                        false,
                        &tb,
                        false,
                        ROUTE,
                        Fidelity::HiFi4,
                        BUDGET,
                        &t,
                        &runs,
                    )
                    .unwrap();
                    let got = read(s, &t);
                    let sentinel = (-7.0f32).to_bits();
                    for r in 0..m {
                        for c in 0..w {
                            let x = source(c).map_or(sentinel, |j| want[r * n + j]);
                            assert_eq!(got[r * w + c], x, "{what}: row {r} column {c}");
                        }
                    }
                    for x in [ta, tb, whole, t] {
                        s.free(x).unwrap();
                    }
                }
            }
        }
        // Refusals, by name.
        let a = s.upload(&fractions(130, 32 * 64), 32, 64).unwrap();
        let b = s.upload(&fractions(131, 64 * 96), 64, 96).unwrap();
        let t = s.empty(32, 256, Elem::F32).unwrap();
        let tall = s.empty(64, 256, Elem::F32).unwrap();
        let mut runs_of = |runs: &[(usize, usize)], t: &DramTensor| {
            s.matmul_dram_into_runs(
                &a,
                false,
                &b,
                false,
                ROUTE,
                Fidelity::HiFi4,
                BUDGET,
                t,
                runs,
            )
            .map_err(|e| e.to_string())
        };
        for (runs, why) in [
            (vec![(0, 64), (64, 64)], "not the product's columns"),
            (vec![(0, 64), (32, 32)], "share a tile column"),
            (vec![(0, 64), (80, 32)], "off a tile column"),
            (vec![(0, 48), (64, 48)], "ends off a tile column"),
        ] {
            let e = runs_of(&runs, &t).expect_err(why);
            assert!(e.contains("a product into runs"), "{why}: {e}");
        }
        assert!(
            runs_of(&[(0, 64), (128, 32)], &tall).is_err(),
            "two tile rows"
        );
        runs_of(&[(192, 32), (0, 64)], &t).expect("taken");
        s.sync().unwrap();
    });
}

// ---------------------------------------------------------------------------------------------
// The Megatron layout's arithmetic on one card (`docs/plans/tensor-parallelism.md` T4 item 14):
// a row-parallel product as two `K` halves, each from zero in the product's own order, added in
// F32 (the first half first) and rounded once at the pack (`Session::matmul_dram_halves_as`, the
// `TT_ROW_PARALLEL=halves` oracle; two cards run its pieces, `matmul_dram_half_into` and
// `halves_sum_as`, and are gated bit for bit against it in `step292`).

/// Rows `r0..r0 + rc` of a row-major `[_, n]` matrix.
fn rows(v: &[f32], n: usize, r0: usize, rc: usize) -> Vec<f32> {
    v[r0 * n..(r0 + rc) * n].to_vec()
}

/// One row-parallel case: `[m, k] @ [k, n]`, split at row `h` of `B`.
#[derive(Clone, Copy, Debug)]
struct Halves {
    m: usize,
    k: usize,
    n: usize,
    h: usize,
    /// A BF16 `A` and a BFP8 `B` (else F32 both).
    packed: bool,
}

const HALVES: &[Halves] = &[
    // A decode row; `o`'s shape scaled down (`K` by heads), even halves.
    Halves {
        m: 1,
        k: 256,
        n: 96,
        h: 128,
        packed: false,
    },
    // Uneven halves, the second ragged (`K` 200: 128 + 72), a ragged `N`.
    Halves {
        m: 7,
        k: 200,
        n: 72,
        h: 128,
        packed: false,
    },
    // A chunk's 32 rows, halves of 3 and 2 tiles.
    Halves {
        m: 32,
        k: 160,
        n: 64,
        h: 96,
        packed: false,
    },
    // The performance contract's operands, a long `K` (the packed-`A` path).
    Halves {
        m: 1,
        k: 1024,
        n: 64,
        h: 512,
        packed: true,
    },
    // `K` 512 split at 256, a streamed product's chunk edge: still not one chain's bits.
    Halves {
        m: 1,
        k: 512,
        n: 256,
        h: 256,
        packed: false,
    },
];

impl Halves {
    fn case(&self, k: usize, n: usize) -> Case {
        Case {
            m: self.m,
            k,
            n,
            packed: self.packed,
        }
    }
}

/// `A`'s columns and `B`'s rows of half `c`, each a tensor of its own as the case stores them.
fn half_operands(s: &mut S, hv: Halves, a: &[f32], b: &[f32], c: usize) -> [DramTensor; 2] {
    let (k0, kc) = [(0, hv.h), (hv.h, hv.k - hv.h)][c];
    let ta = operand_a(s, hv.case(kc, hv.n), &cols(a, hv.k, k0, kc));
    let tb = operand_b(s, hv.case(kc, hv.n), &rows(b, hv.n, k0, kc), 0, hv.n);
    [ta, tb]
}

/// The oracle's product: `A` whole, `B` as its two row blocks.
fn halves_product(s: &mut S, hv: Halves, ta: &DramTensor, b: &[f32]) -> Vec<u32> {
    let lo = operand_b(s, hv.case(hv.h, hv.n), &rows(b, hv.n, 0, hv.h), 0, hv.n);
    let hi = operand_b(
        s,
        hv.case(hv.k - hv.h, hv.n),
        &rows(b, hv.n, hv.h, hv.k - hv.h),
        0,
        hv.n,
    );
    let out = s
        .matmul_dram_halves_as(ta, [&lo, &hi], ROUTE, Fidelity::HiFi4, BUDGET, Elem::F32)
        .unwrap();
    let bits = read(s, &out);
    for t in [out, lo, hi] {
        s.free(t).unwrap();
    }
    bits
}

/// BF16 values (exact in TF32's `Src`, so the specification model's bound holds), the first
/// `h` columns of each row scaled by `big`, the rest by `small`: a large first partial and a
/// small second, where one chain and two halves round differently.
fn skewed(seed: u64, m: usize, k: usize, h: usize, big: f32, small: f32) -> Vec<f32> {
    fractions(seed, m * k)
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            let s = if i % k < h { big } else { small };
            f32::from_bits(u32::from(bf16(v * s)) << 16)
        })
        .collect()
}

/// The halves order on one card is the host's model of it, bit for bit: integers against the
/// host's exact product (an oracle independent of the device); fractions (F32 and BFP8 `B`)
/// against each half's partial made by today's product of that half's own operands (uploaded on
/// their own: no view, no partials tensor) and added on the host in F32, ties-even. Against
/// one card's default (one `K` chain) every output lies within the bound the Matrix Unit's
/// specification model derives (`tt_tests::matrix_unit::dot`: each chain's bound against the
/// exact dot of its operands, plus half an ulp of the halves' add), and on skewed inputs some
/// differ (**the one-chain control bites**: the oracle really is the halves). The halves added
/// card 1's first are the same bits (two IEEE terms commute: a check, not a control).
#[test]
fn the_halves_order_is_the_host_model_and_within_the_chains_bound() {
    use tt_tests::matrix_unit::{dot, MEASURED};
    with_session(|s| {
        for &hv in HALVES {
            let Halves { m, k, n, h, .. } = hv;
            // Integers: exact.
            let (a, b) = (integers(11, m * k), integers(12, k * n));
            let ta = operand_a(s, hv.case(k, n), &a);
            let got = halves_product(s, hv, &ta, &b);
            s.free(ta).unwrap();
            assert_eq!(got, bits(&host_matmul(&a, &b, m, k, n)), "{hv:?}: integers");

            // Fractions: the halves' partials by today's product, added on the host.
            let (a, b) = (
                skewed(13, m, k, h, 256.0, 1.0 / 64.0),
                skewed(14, 1, k * n, 0, 1.0, 1.0),
            );
            let ta = operand_a(s, hv.case(k, n), &a);
            let got = halves_product(s, hv, &ta, &b);
            let mut partials = Vec::new();
            for c in 0..2 {
                let [pa, pb] = half_operands(s, hv, &a, &b, c);
                let p = product(s, &pa, &pb, Elem::F32);
                partials.push(read(s, &p));
                for t in [p, pa, pb] {
                    s.free(t).unwrap();
                }
            }
            let model: Vec<u32> = (0..m * n)
                .map(|i| {
                    (f32::from_bits(partials[0][i]) + f32::from_bits(partials[1][i])).to_bits()
                })
                .collect();
            assert_eq!(got, model, "{hv:?}: the halves' model");
            if hv.packed {
                s.free(ta).unwrap();
                continue;
            }
            // Against one chain: within the specification model's bound, and not the same.
            let tb = operand_b(s, hv.case(k, n), &b, 0, n);
            let chain = product(s, &ta, &tb, Elem::F32);
            let chain = read(s, &chain);
            s.free(tb).unwrap();
            s.free(ta).unwrap();
            let mut differ = 0;
            for i in 0..m {
                for j in 0..n {
                    let col: Vec<f32> = (0..k).map(|p| b[p * n + j]).collect();
                    let row = &a[i * k..(i + 1) * k];
                    let bound = |lo: usize, hi: usize| dot(&row[lo..hi], &col[lo..hi], MEASURED).1;
                    let (x, c) = (
                        f32::from_bits(got[i * n + j]),
                        f32::from_bits(chain[i * n + j]),
                    );
                    let half_ulp = (f64::from(f32::from_bits(x.abs().to_bits() + 1))
                        - f64::from(x.abs()))
                        / 2.0;
                    let bound = bound(0, h) + bound(h, k) + bound(0, k) + half_ulp;
                    assert!(
                        (f64::from(x) - f64::from(c)).abs() <= bound,
                        "{hv:?} ({i}, {j}): halves {x}, one chain {c}, bound {bound}"
                    );
                    differ += usize::from(x.to_bits() != c.to_bits());
                }
            }
            assert!(
                differ > 0,
                "{hv:?}: the halves are one chain's bits everywhere"
            );
            eprintln!("{hv:?}: {differ} of {} differ from one chain", m * n);
        }

        // The halves added card 1's first: the same bits.
        let hv = HALVES[1];
        let (a, b) = (
            skewed(15, hv.m, hv.k, hv.h, 256.0, 1.0 / 64.0),
            fractions(16, hv.k * hv.n),
        );
        let ta = operand_a(s, hv.case(hv.k, hv.n), &a);
        let np = hv.n.div_ceil(32) * 32;
        let partials = s.empty(hv.m, 2 * np, Elem::F32).unwrap();
        for c in 0..2 {
            let [pa, tb] = half_operands(s, hv, &a, &b, c);
            s.free(pa).unwrap();
            let into = partials.run_view(c * np, hv.m, hv.n).unwrap();
            s.matmul_dram_half_into(&ta, c * hv.h, &tb, ROUTE, Fidelity::HiFi4, BUDGET, &into)
                .unwrap();
            s.free(tb).unwrap();
        }
        let first = s
            .halves_sum_as(&partials, [0, np], hv.n, Elem::F32)
            .unwrap();
        let swapped = s
            .halves_sum_as(&partials, [np, 0], hv.n, Elem::F32)
            .unwrap();
        let (first_bits, swapped_bits) = (read(s, &first), read(s, &swapped));
        assert_eq!(first_bits, swapped_bits, "two halves added in either order");
        for t in [first, swapped, partials, ta] {
            s.free(t).unwrap();
        }
    });
}

/// **Negative control** for the halves order: the second half's `A` read one tile column early
/// (its rows of `B` against the wrong columns of `A`) is not the host's exact product; and what
/// the halves cannot name is refused by name: a `K` split off a tile, `A` of more than 32 rows,
/// halves of two widths, an F32 partial that is not F32, a sum into an integer.
#[test]
fn a_k_half_off_by_a_tile_is_caught_and_refusals_are_named() {
    with_session(|s| {
        let hv = HALVES[2];
        let Halves { m, k, n, h, .. } = hv;
        let (a, b) = (integers(21, m * k), integers(22, k * n));
        let ta = operand_a(s, hv.case(k, n), &a);
        let halves = [0, 1].map(|c| {
            let [pa, pb] = half_operands(s, hv, &a, &b, c);
            s.free(pa).unwrap();
            pb
        });
        let np = n.div_ceil(32) * 32;
        let partials = s.empty(m, 2 * np, Elem::F32).unwrap();
        for (c, k0) in [(0, 0), (1, h - 32)] {
            let into = partials.run_view(c * np, m, n).unwrap();
            s.matmul_dram_half_into(&ta, k0, &halves[c], ROUTE, Fidelity::HiFi4, BUDGET, &into)
                .unwrap();
        }
        let off = s.halves_sum_as(&partials, [0, np], n, Elem::F32).unwrap();
        let off_bits = read(s, &off);
        assert_ne!(
            off_bits,
            bits(&host_matmul(&a, &b, m, k, n)),
            "a K half one tile off, and the product was exact"
        );
        let refused = |r: Result<(), tt_kernels::tensor::TensorError>| r.unwrap_err().to_string();
        let into = partials.run_view(np, m, n).unwrap();
        let e = refused(s.matmul_dram_half_into(
            &ta,
            h + 16,
            &halves[1],
            ROUTE,
            Fidelity::HiFi4,
            BUDGET,
            &into,
        ));
        assert!(e.contains("not on a tile boundary"), "{e}");
        let tall = s.upload(&integers(23, 64 * k), 64, k).unwrap();
        let e = refused(s.matmul_dram_half_into(
            &tall,
            h,
            &halves[1],
            ROUTE,
            Fidelity::HiFi4,
            BUDGET,
            &into,
        ));
        assert!(e.contains("more than 32 rows"), "{e}");
        let e = s
            .matmul_dram_halves_as(
                &tall,
                [&halves[0], &halves[1]],
                ROUTE,
                Fidelity::HiFi4,
                BUDGET,
                Elem::F32,
            )
            .unwrap_err()
            .to_string();
        assert!(e.contains("at most 32"), "{e}");
        let narrow = s.upload(&integers(24, (k - h) * 32), k - h, 32).unwrap();
        let e = s
            .matmul_dram_halves_as(
                &ta,
                [&halves[0], &narrow],
                ROUTE,
                Fidelity::HiFi4,
                BUDGET,
                Elem::F32,
            )
            .unwrap_err()
            .to_string();
        assert!(e.contains("of one width"), "{e}");
        let bf = s.bf16_from_f32(&partials).unwrap();
        let bf = DramTensor::from_bf16(bf, Pad::Undefined);
        let e = refused(s.matmul_dram_half_into(
            &ta,
            0,
            &halves[0],
            ROUTE,
            Fidelity::HiFi4,
            BUDGET,
            &bf.run_view(0, m, n).unwrap(),
        ));
        assert!(e.contains("its partial is F32"), "{e}");
        let e = s
            .halves_sum_as(&partials, [0, np], n, Elem::I32)
            .unwrap_err()
            .to_string();
        assert!(e.contains("halves' sum"), "{e}");
        for t in [off, partials, ta, tall, narrow, bf] {
            s.free(t).unwrap();
        }
        for t in halves {
            s.free(t).unwrap();
        }
    });
}

// ---------------------------------------------------------------------------------------------
// The dense form of a row-parallel product's partial (`docs/plans/tensor-parallelism.md` T4 item
// 15, lever 3): each tile's rows `0..m'` of faces 0 and 1 end to end (`Session::rows_to_dense`),
// and back (`Session::rows_from_dense`).

/// Where the host's model of the dense form puts `[m, n]`'s value `(i, j)` in a `[32, 32 t]` view
/// of the dense slots: tile `kk = j / 32`, face `h = (j % 32) / 16`, its share's byte `(2 kk + h)
/// 64 m' + 64 i + 4 (j % 16)`, then that byte's slot and datum in face order.
fn dense_position(i: usize, j: usize, r: usize) -> (usize, usize) {
    let (kk, h) = (j / 32, (j % 32) / 16);
    let p = (2 * kk + h) * 64 * r + 64 * i + 4 * (j % 16);
    let (slot, d) = (p / 4096, (p % 4096) / 4);
    let (f, fr, fc) = (d / 256, (d % 256) / 16, d % 16);
    ((f / 2) * 16 + fr, slot * 32 + (f % 2) * 16 + fc)
}

/// The dense form is the host's model of it, value for value (each of `[m, n]`'s live values at
/// the place [`dense_position`] names, read back through a `[32, 32 t]` view of its slots), and
/// back into a sentinel the same rows bit for bit: 1, 7 (as 8) and 16 rows; `N` 2,048 (a decode row's partial: 2 slots), 72 (ragged) and 256; fractions with
/// signed zeros, a NaN, infinities and subnormals (data movement only). **Negative controls:** the
/// dense run read 16 bytes late (`tensor::probe_dense_skew`: the mover's smallest shift; a
/// one-element shift is refused by its alignment check) and each tile's rows taken from row 1
/// (`tensor::probe_dense_first_row`: another batch index's row) each fail the round trip.
#[test]
fn a_partials_dense_form_is_the_hosts_and_round_trips() {
    use tt_kernels::tensor::{dense_rows, dense_slots};
    with_session(|s| {
        for (m, n) in [(1usize, 2048usize), (7, 72), (16, 256), (1, 72)] {
            let what = format!("[{m}, {n}]");
            let mut v = fractions(31 + m as u64, m * n);
            for (i, x) in [0.0f32, -0.0, f32::NAN, f32::INFINITY, -f32::INFINITY, 1e-40]
                .into_iter()
                .enumerate()
            {
                v[(i * 37) % (m * n)] = x;
            }
            let src = s.upload(&v, m, n).unwrap();
            let (r, t) = (dense_rows(m).unwrap(), dense_slots(m, n).unwrap());
            if (m, n) == (1, 2048) {
                assert_eq!(t, 2, "a decode row's partial in 2 slots");
            }
            let dense = s.upload(&vec![-3.0f32; 32 * 32 * t], 32, 32 * t).unwrap();
            s.rows_to_dense(&src, &dense).unwrap();
            let got = s.download_bits(&dense).unwrap();
            for i in 0..m {
                for j in 0..n {
                    let (pr, pc) = dense_position(i, j, r);
                    assert_eq!(
                        got[pr * 32 * t + pc],
                        v[i * n + j].to_bits(),
                        "{what}: value ({i}, {j}) in the dense form"
                    );
                }
            }
            let back = |s: &mut S| {
                let shaped = s.upload(&vec![-5.0f32; m * n], m, n).unwrap();
                s.rows_from_dense(&dense, &shaped).unwrap();
                let bits = s.download_bits(&shaped).unwrap();
                s.free(shaped).unwrap();
                bits
            };
            assert_eq!(back(s), bits(&v), "{what}: back into its rows");
            tt_kernels::tensor::probe_dense_skew(16);
            let skewed = back(s);
            tt_kernels::tensor::probe_dense_skew(0);
            assert_ne!(
                skewed,
                bits(&v),
                "{what}: read 16 bytes late, and the rows matched"
            );
            // 16 rows fill faces 0 and 1's rows: no other row to take (refused, gated below).
            if r < 16 {
                tt_kernels::tensor::probe_dense_first_row(1);
                s.rows_to_dense(&src, &dense).unwrap();
                tt_kernels::tensor::probe_dense_first_row(0);
                assert_ne!(
                    back(s),
                    bits(&v),
                    "{what}: rows from row 1, and they matched"
                );
            }
            for t in [src, dense] {
                s.free(t).unwrap();
            }
        }
    });
}

/// What the dense form cannot carry is refused by name: 17 rows (whole tiles carry more), a BF16
/// tensor, two tile rows, a dense tensor short of its slots, rows taken past a face.
#[test]
fn the_dense_forms_refusals_are_named() {
    with_session(|s| {
        let refused = |r: Result<(), tt_kernels::tensor::TensorError>| r.unwrap_err().to_string();
        let dense = s.upload(&vec![0.0f32; 32 * 64], 32, 64).unwrap();
        let tall = s.upload(&fractions(41, 17 * 64), 17, 64).unwrap();
        assert!(refused(s.rows_to_dense(&tall, &dense)).contains("1 to 16 rows"));
        let row = s.upload(&fractions(42, 64), 1, 64).unwrap();
        let bf = DramTensor::from_bf16(s.bf16_from_f32(&row).unwrap(), Pad::Zero);
        assert!(refused(s.rows_to_dense(&bf, &dense)).contains("FP32 only"));
        let two = s.upload(&fractions(43, 64 * 64), 64, 64).unwrap();
        assert!(refused(s.rows_to_dense(&two, &dense)).contains("rows"));
        let wide = s.upload(&fractions(44, 16 * 2048), 16, 2048).unwrap();
        assert!(refused(s.rows_to_dense(&wide, &dense)).contains("needs"));
        let eight = s.upload(&fractions(45, 8 * 64), 8, 64).unwrap();
        tt_kernels::tensor::probe_dense_first_row(9);
        let e = refused(s.rows_to_dense(&eight, &dense));
        tt_kernels::tensor::probe_dense_first_row(0);
        assert!(e.contains("past a face"), "{e}");
        assert!(refused(s.rows_from_dense(&dense, &tall)).contains("1 to 16 rows"));
        for t in [dense, tall, row, bf, two, wide, eight] {
            s.free(t).unwrap();
        }
    });
}

/// Item 16 (a) (T4): a `K` half's product whose rows are packed dense by the jobs that wrote them
/// (`Session::matmul_dram_half_dense`) is the product and the plain pack bit for bit (the row form,
/// and every live value of the dense form at the place the host's layout model names: 1 and 7
/// rows, `N` 2,048 and 72, integers, the host's product), eager and captured, and after each of
/// three replays with new inputs (so a trace whose pack went missing fails here: silicon run
/// `1796019xxx` at `38d98d5`, where a block's measured candidates took the dense target). On the
/// session's own grid, the pack is dealt as its product (`probe_last_dense_dealt`) and then shares
/// the product's op in the trace (its barrier dropped). **Negative control:** each tile packed by
/// the job after its writer's (`tensor::probe_dense_misdeal`, another unit): the same bits, the
/// barrier kept, the pack an op of its own.
#[test]
fn a_halfs_rows_packed_by_its_writers_share_its_op() {
    use tt_kernels::tensor::{dense_rows, dense_slots};
    with_session(|s| {
        for (m, k, n) in [(1usize, 256usize, 2048usize), (7, 128, 72)] {
            let what = format!("[{m}, {k}] x [{k}, {n}]");
            let (k0, kc) = (64, k - 64);
            let b = integers(52, kc * n);
            let ta = s.upload(&integers(51, m * k), m, k).unwrap();
            let tb = s.upload(&b, kc, n).unwrap();
            let (r, t) = (dense_rows(m).unwrap(), dense_slots(m, n).unwrap());
            let np = n.div_ceil(32) * 32;
            // The host's product of input `a`'s `K` half, and where its values lie in the dense
            // form (a `[32, 32 t]` view of its slots).
            let host = |a: &[f32]| {
                let rows: Vec<f32> = (0..m)
                    .flat_map(|i| a[i * k + k0..i * k + k].to_vec())
                    .collect();
                host_matmul(&rows, &b, m, kc, n)
            };
            let dense_ok = |d: &[u32], want: &[f32]| {
                (0..m).all(|i| {
                    (0..n).all(|j| {
                        let (pr, pc) = dense_position(i, j, r);
                        d[pr * 32 * t + pc] == want[i * n + j].to_bits()
                    })
                })
            };
            let rows = s.empty(m, np, Elem::F32).unwrap();
            let into = rows.run_view(0, m, n).unwrap();
            let d = s.empty(32, 32 * t, Elem::F32).unwrap();
            let product = |s: &mut S| {
                s.matmul_dram_half_dense(&ta, k0, &tb, ROUTE, Fidelity::HiFi4, BUDGET, &into, &d)
                    .unwrap()
            };
            // Eager.
            let a0 = integers(51, m * k);
            product(s);
            let want = host(&a0);
            assert_eq!(read(s, &into), bits(&want), "{what}: eager rows");
            assert!(
                dense_ok(&s.download_bits(&d).unwrap(), &want),
                "{what}: eager dense"
            );
            // Captured, then replayed with new inputs: both forms each round.
            let captured = |s: &mut S| {
                s.sync().unwrap();
                s.begin_trace().unwrap();
                product(s);
                let dealt = s.probe_last_dense_dealt();
                let id = s.end_trace().unwrap();
                let merged = s
                    .trace_ops(id)
                    .unwrap()
                    .iter()
                    .any(|o| o.what.contains("matmul") && o.what.contains("dense rows"));
                let packs = s
                    .trace_ops(id)
                    .unwrap()
                    .iter()
                    .any(|o| o.what.contains("dense rows"));
                (id, dealt, merged, packs)
            };
            let (id, dealt, merged, packs) = captured(s);
            assert!(packs, "{what}: the trace holds no pack");
            assert_eq!(
                dealt,
                Some(true),
                "{what}: not dealt as its product on this grid"
            );
            assert!(merged, "{what}: dealt, and the pack kept its barrier");
            for round in 0..3u64 {
                let a = integers(60 + round, m * k);
                s.write(&ta, &a).unwrap();
                s.replay(id).unwrap();
                let want = host(&a);
                assert_eq!(read(s, &into), bits(&want), "{what}: round {round}, rows");
                assert!(
                    dense_ok(&s.download_bits(&d).unwrap(), &want),
                    "{what}: round {round}, the dense form"
                );
            }
            s.release_trace(id).unwrap();
            // The control.
            tt_kernels::tensor::probe_dense_misdeal(true);
            let (id, dealt, merged, packs) = captured(s);
            tt_kernels::tensor::probe_dense_misdeal(false);
            assert!(packs && dealt == Some(true), "{what}: mis-dealt");
            assert!(
                !merged,
                "{what}: mis-dealt, and the pack shared the product's op"
            );
            let a = integers(70, m * k);
            s.write(&ta, &a).unwrap();
            s.replay(id).unwrap();
            assert!(
                dense_ok(&s.download_bits(&d).unwrap(), &host(&a)),
                "{what}: mis-dealt, the dense form"
            );
            s.release_trace(id).unwrap();
            for x in [rows, d, ta, tb] {
                s.free(x).unwrap();
            }
        }
    });
}

/// Item 16 (T4), the unpack removed: an element-wise op whose `b` is read from a dense form
/// (`Session::eltwise_blocks_dense_b_as`, each tile's face rows read into its slot as the op
/// gathers) is the op over `b`'s tiles bit for bit: `ADD` and `ADD_ADD` (the halves' sum with the
/// residual), 1 and 7 rows, `N` 2,048 and 96, fractions with signed zeros, infinities and a NaN.
/// **Negative control:** the dense form read 16 bytes late (`tensor::probe_dense_skew`) differs.
/// Refused by name: `a` of another row count than the form, more than 16 rows.
#[test]
fn an_operand_read_from_its_dense_form_is_its_tiles() {
    use tt_kernels::sfpu::ops::kind_sfpu;
    use tt_kernels::tensor::{dense_slots, BlockOperand, Eltwise};
    with_session(|s| {
        for (m, n) in [(1usize, 2048usize), (7, 96)] {
            let what = format!("[{m}, {n}]");
            let mut vals = [
                fractions(81, m * n),
                fractions(82, m * n),
                fractions(83, m * n),
            ];
            for (i, x) in [0.0f32, -0.0, f32::INFINITY, f32::NAN]
                .into_iter()
                .enumerate()
            {
                vals[1][i * 5] = x;
            }
            let [ta, tb, tc] = vals.clone().map(|v| s.upload(&v, m, n).unwrap());
            let t = dense_slots(m, n).unwrap();
            let dense = s.empty(32, 32 * t, Elem::F32).unwrap();
            s.rows_to_dense(&tb, &dense).unwrap();
            for (kind, third) in [(tt_kernels::kind::ADD, false), (kind_sfpu::ADD_ADD, true)] {
                let op = Eltwise {
                    kind,
                    scalar: 0.0,
                    scalar2: 0.0,
                };
                let c = third.then(|| BlockOperand::whole(&tc));
                let want = s
                    .eltwise_blocks_as(
                        op,
                        BlockOperand::whole(&ta),
                        Some(BlockOperand::whole(&tb)),
                        c,
                        None,
                    )
                    .unwrap();
                let got = s
                    .eltwise_blocks_dense_b_as(op, BlockOperand::whole(&ta), &dense, m, c, None)
                    .unwrap();
                let (w, g) = (read(s, &want), read(s, &got));
                assert_eq!(g, w, "{what} {kind:#x}: from the dense form");
                tt_kernels::tensor::probe_dense_skew(16);
                let late = s
                    .eltwise_blocks_dense_b_as(op, BlockOperand::whole(&ta), &dense, m, c, None)
                    .unwrap();
                tt_kernels::tensor::probe_dense_skew(0);
                assert_ne!(
                    read(s, &late),
                    w,
                    "{what} {kind:#x}: read late, and it matched"
                );
                for x in [want, got, late] {
                    s.free(x).unwrap();
                }
            }
            let add = Eltwise {
                kind: tt_kernels::kind::ADD,
                scalar: 0.0,
                scalar2: 0.0,
            };
            if m > 1 {
                let e = s
                    .eltwise_blocks_dense_b_as(add, BlockOperand::whole(&ta), &dense, 1, None, None)
                    .unwrap_err()
                    .to_string();
                assert!(e.contains("dense form of 1 rows"), "{e}");
            }
            for x in [ta, tb, tc, dense] {
                s.free(x).unwrap();
            }
        }
        let tall = s.upload(&fractions(84, 17 * 64), 17, 64).unwrap();
        let dense = s.empty(32, 64, Elem::F32).unwrap();
        let add = Eltwise {
            kind: tt_kernels::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let e = s
            .eltwise_blocks_dense_b_as(add, BlockOperand::whole(&tall), &dense, 17, None, None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("at most 16 rows"), "{e}");
        for x in [tall, dense] {
            s.free(x).unwrap();
        }
    });
}
