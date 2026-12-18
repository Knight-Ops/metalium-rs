//! The Gated DeltaNet's delta rule chunkwise, its in-order part as one op
//! (`docs/plans/compute-bound-prefill.md`, Q3): `tt_kernels::delta_blocks` through
//! `burn_tt::delta_blocks`, each value head's state read into L1 once, carried through every
//! 32-row block (`V' = U - W S`, `O = Qg S + P V'`, `S = gamma S + Kd^T V'`) and written back once.
//!
//! The claims, over Qwen4's heads (32 value heads, `[128, 128]` states, two blocks) and two small
//! shapes whose `kd` and `vd` differ (`[64, 32]` over three blocks, `[32, 96]` over two), each
//! chunk's last rows padding (log decay 0, write strength 0) and one row's decay near `exp`'s floor:
//! - **The recurrence, within its derived bound:** the op's outputs and state lie within the
//!   rigorous bound (`tt_models::delta_bound`, `Units::CARD_HIFI4`: TF32 operands, the Matrix
//!   Unit's group quantum, an ulp of `Dst` an add) of an independent oracle, the recurrence in f64
//!   on the same operands. The operands are the WY form's wide part computed here in f64 (`T` by
//!   forward substitution, not the model's merged power product) and rounded to F32. The fused
//!   `O` (`Qg S` and `P V'` in one accumulation) is bounded as the one product it is.
//! - **Negative controls:** the op fed two blocks out of order, and with one head's `gamma` 1 (its
//!   state not decayed), each falls outside that bound.
//! - **Traced, in place:** captured over a set whose state is the rule's, the op writes the state
//!   the capture owns (one op, no write-back `copy_into`), and two replays over two chunks' operands
//!   give the eager op's outputs and states bit for bit.
//!
//! What establishes the whole form (wide part, then this op): the algorithm against the
//! token-at-a-time rule within flex's tight bound (`qwen35::chunkwise_tests`), and the measurement
//! `probe_the_blocked_rule_against_the_exact_rule` here, the card's error beside the token op's.

use burn::tensor::{backend::Backend, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, SharedStateTraces, TileChoice, TtBackend, TtTensor};
use tt_models::delta_bound::{Bounded, Units};
use tt_tests::burn_device::{with_device, Config};

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Config::default()
    }
}

/// The rows of a block.
const C: usize = 32;

#[derive(Clone, Copy, Debug)]
struct Case {
    vh: usize,
    kh: usize,
    kd: usize,
    vd: usize,
    t: usize,
    /// Rows past this are padding.
    fed: usize,
}

/// A deterministic stream of uniforms in `[lo, hi)`.
fn uniform(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            lo + (hi - lo) * ((x >> 40) as f32 / (1u64 << 24) as f32)
        })
        .collect()
}

fn unit_rows(mut x: Vec<f32>, width: usize, scale: f32) -> Vec<f32> {
    for row in x.chunks_mut(width) {
        let n = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        row.iter_mut().for_each(|v| *v = *v / n * scale);
    }
    x
}

/// `[s, q, k, v, g, beta]` host values in the model's layouts: `s` `[vh, kd, vd]`, `q`, `k`
/// `[t, kh, kd]`, `v` `[t, vh, vd]`, `g`, `beta` `[t, vh]`. Keys alike to `mix` (each the unit sum
/// of its own direction and its key head's shared one; 0: unrelated), log decays in `[-0.3, 0]`
/// with row 3's -30, write strengths in `[0, 1)` with row 5's 0 and row 6's 1, padding rows past
/// `fed`.
fn inputs(c: Case, seed: u64, mix: f32) -> [Vec<f32>; 6] {
    let Case {
        vh,
        kh,
        kd,
        vd,
        t,
        fed,
    } = c;
    let q = unit_rows(
        uniform(seed, t * kh * kd, -1.0, 1.0),
        kd,
        (kd as f32).powf(-0.5),
    );
    let shared = uniform(seed + 9, kh * kd, -1.0, 1.0);
    let k: Vec<f32> = uniform(seed + 1, t * kh * kd, -1.0, 1.0)
        .chunks(kd)
        .enumerate()
        .flat_map(|(i, row)| {
            let h = i % kh;
            row.iter()
                .zip(&shared[h * kd..(h + 1) * kd])
                .map(|(a, b)| (1.0 - mix) * a + mix * b)
                .collect::<Vec<_>>()
        })
        .collect();
    let k = unit_rows(k, kd, 1.0);
    let v = uniform(seed + 3, t * vh * vd, -1.0, 1.0);
    let s = uniform(seed + 4, vh * kd * vd, -0.3, 0.3);
    let mut g = uniform(seed + 5, t * vh, -0.3, 0.0);
    let mut beta = uniform(seed + 6, t * vh, 0.0, 1.0);
    for h in 0..vh {
        g[3 * vh + h] = -30.0;
        beta[5 * vh + h] = 0.0;
        beta[6 * vh + h] = 1.0;
        for r in fed..t {
            g[r * vh + h] = 0.0;
            beta[r * vh + h] = 0.0;
        }
    }
    [s, q, k, v, g, beta]
}

/// The wide part's operands in the layouts `burn_tt::delta_blocks` takes, F32: `w`, `qg`
/// `[vh, tp, kd]`, `u` `[vh, tp, vd]`, `p` `[vh, tp, 32]`, `kdt` `[vh, nb kd, 32]`, `gamma`
/// `[vh, tp]`.
#[derive(Clone)]
struct Parts {
    w: Vec<f32>,
    u: Vec<f32>,
    qg: Vec<f32>,
    p: Vec<f32>,
    kdt: Vec<f32>,
    gamma: Vec<f32>,
}

/// The wide part in f64, rounded to F32 at the end: per value head and block of 32 rows (the
/// rows past `t` zero, with log decay and write strength 0), `G` the running log decay,
/// `A = strictly_lower(beta K K^T exp(G_i - G_j))`, `T = (I + A)^-1` by forward substitution,
/// `W = T (beta K exp(G))`, `U = T (beta V)`, `Qg = Q exp(G)`, `P = lower_incl(Q K^T
/// exp(G_i - G_j))`, `Kd^T = (K exp(G_last - G))^T`, `gamma = exp(G_last)`.
fn wide(c: Case, x: &[Vec<f32>; 6]) -> Parts {
    let Case {
        vh, kh, kd, vd, t, ..
    } = c;
    let [_, q, k, v, g, beta] = x;
    let nb = t.div_ceil(C);
    let tp = nb * C;
    let mut out = Parts {
        w: vec![0.0; vh * tp * kd],
        u: vec![0.0; vh * tp * vd],
        qg: vec![0.0; vh * tp * kd],
        p: vec![0.0; vh * tp * C],
        kdt: vec![0.0; vh * nb * kd * C],
        gamma: vec![0.0; vh * tp],
    };
    for h in 0..vh {
        let kh_of = h / (vh / kh);
        for b in 0..nb {
            let row =
                |all: &[f32], heads: usize, which: usize, width: usize, i: usize| -> Vec<f64> {
                    let r = b * C + i;
                    if r >= t {
                        return vec![0.0; width];
                    }
                    all[(r * heads + which) * width..(r * heads + which + 1) * width]
                        .iter()
                        .map(|&x| x as f64)
                        .collect()
                };
            let scalar = |all: &[f32], i: usize| {
                let r = b * C + i;
                if r >= t {
                    0.0
                } else {
                    all[r * vh + h] as f64
                }
            };
            let qs: Vec<Vec<f64>> = (0..C).map(|i| row(q, kh, kh_of, kd, i)).collect();
            let ks: Vec<Vec<f64>> = (0..C).map(|i| row(k, kh, kh_of, kd, i)).collect();
            let vs: Vec<Vec<f64>> = (0..C).map(|i| row(v, vh, h, vd, i)).collect();
            let bs: Vec<f64> = (0..C).map(|i| scalar(beta, i)).collect();
            let mut big_g = vec![0.0f64; C];
            let mut acc = 0.0;
            for (i, x) in big_g.iter_mut().enumerate() {
                acc += scalar(g, i);
                *x = acc;
            }
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let a = |i: usize, j: usize| bs[i] * dot(&ks[i], &ks[j]) * (big_g[i] - big_g[j]).exp();
            let mut tm = vec![vec![0.0f64; C]; C];
            for i in 0..C {
                for j in 0..=i {
                    let mut x = if i == j { 1.0 } else { 0.0 };
                    for (m, row) in tm.iter().enumerate().take(i).skip(j) {
                        x -= a(i, m) * row[j];
                    }
                    tm[i][j] = x;
                }
            }
            let last = big_g[C - 1];
            for i in 0..C {
                let r = h * tp + b * C + i;
                for col in 0..kd {
                    let w: f64 = (0..=i)
                        .map(|j| tm[i][j] * bs[j] * ks[j][col] * big_g[j].exp())
                        .sum();
                    out.w[r * kd + col] = w as f32;
                    out.qg[r * kd + col] = (qs[i][col] * big_g[i].exp()) as f32;
                    out.kdt[((h * nb + b) * kd + col) * C + i] =
                        (ks[i][col] * (last - big_g[i]).exp()) as f32;
                }
                for col in 0..vd {
                    let u: f64 = (0..=i).map(|j| tm[i][j] * bs[j] * vs[j][col]).sum();
                    out.u[r * vd + col] = u as f32;
                }
                for j in 0..=i {
                    out.p[r * C + j] = (dot(&qs[i], &ks[j]) * (big_g[i] - big_g[j]).exp()) as f32;
                }
                out.gamma[r] = last.exp() as f32;
            }
        }
    }
    out
}

/// Head `h`'s block `b`'s operands as exact [`Bounded`] values: `W`, `U`, `Qg`, `P`, `Kd^T`, and
/// `gamma`.
fn block_of(c: Case, x: &Parts, h: usize, b: usize) -> ([Bounded; 5], f64) {
    let Case { t, kd, vd, .. } = c;
    let tp = t.div_ceil(C) * C;
    let nb = tp / C;
    let rows = |all: &[f32], width: usize| {
        let r = h * tp + b * C;
        Bounded::exact(
            C,
            width,
            all[r * width..(r + C) * width]
                .iter()
                .map(|&v| v as f64)
                .collect(),
        )
    };
    let kdt = {
        let r = (h * nb + b) * kd;
        Bounded::exact(
            kd,
            C,
            x.kdt[r * C..(r + kd) * C]
                .iter()
                .map(|&v| v as f64)
                .collect(),
        )
    };
    (
        [
            rows(&x.w, kd),
            rows(&x.u, vd),
            rows(&x.qg, kd),
            rows(&x.p, C),
            kdt,
        ],
        x.gamma[h * tp + b * C] as f64,
    )
}

/// `[a | b]`.
fn hcat(a: &Bounded, b: &Bounded) -> Bounded {
    assert_eq!(a.rows, b.rows);
    let cols = a.cols + b.cols;
    let mut out = Bounded::exact(a.rows, cols, vec![0.0; a.rows * cols]);
    for r in 0..a.rows {
        for (x, c0) in [(a, 0), (b, a.cols)] {
            for c in 0..x.cols {
                out.v[r * cols + c0 + c] = x.v[r * x.cols + c];
                out.e[r * cols + c0 + c] = x.e[r * x.cols + c];
            }
        }
    }
    out
}

/// `[a ; b]`.
fn vcat(a: &Bounded, b: &Bounded) -> Bounded {
    assert_eq!(a.cols, b.cols);
    Bounded {
        rows: a.rows + b.rows,
        cols: a.cols,
        v: a.v.iter().chain(&b.v).copied().collect(),
        e: a.e.iter().chain(&b.e).copied().collect(),
    }
}

/// The recurrence of head `h` from state `s` (`[vh, kd, vd]`) over every block, as the op computes
/// it, in f64 with its bound on the card: its outputs `[tp, vd]` and its state after.
fn recurrence(c: Case, s: &[f32], x: &Parts, h: usize) -> (Bounded, Bounded) {
    let Case { kd, vd, t, .. } = c;
    let u = Units::CARD_HIFI4;
    let nb = t.div_ceil(C);
    let mut st = Bounded::exact(
        kd,
        vd,
        s[h * kd * vd..(h + 1) * kd * vd]
            .iter()
            .map(|&v| v as f64)
            .collect(),
    );
    let mut outs: Vec<Bounded> = Vec::new();
    for b in 0..nb {
        let ([w, up, qg, p, kdt], gamma) = block_of(c, x, h, b);
        let fresh = up.sub(&w.matmul(&st, u), u);
        outs.push(hcat(&qg, &p).matmul(&vcat(&st, &fresh), u));
        let wide = Bounded::exact(kd, vd, vec![gamma; kd * vd]);
        st = st.mul(&wide, u).add(&kdt.matmul(&fresh, u), u);
    }
    let out = Bounded {
        rows: nb * C,
        cols: vd,
        v: outs.iter().flat_map(|o| o.v.iter().copied()).collect(),
        e: outs.iter().flat_map(|o| o.e.iter().copied()).collect(),
    };
    (out, st)
}

fn upload<const D: usize>(
    v: &[f32],
    shape: [usize; D],
    d: &burn_tt::TtDevice,
) -> Tensor<TtBackend, D> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), d)
}

fn host<const D: usize>(t: Tensor<TtBackend, D>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

/// The op on the card from `s` over `x`: its outputs as it writes them, `[vh, tp, vd]`, and its
/// state `[vh, kd, vd]`.
fn on_card_raw(c: Case, s: &[f32], x: &Parts, d: &burn_tt::TtDevice) -> (Vec<f32>, Vec<f32>) {
    let Case { vh, kd, vd, t, .. } = c;
    let nb = t.div_ceil(C);
    let tp = nb * C;
    let (o, st) = burn_tt::delta_blocks(
        &upload(s, [1, vh, kd, vd], d),
        &upload(&x.w, [1, vh, tp, kd], d),
        &upload(&x.u, [1, vh, tp, vd], d),
        &upload(&x.qg, [1, vh, tp, kd], d),
        &upload(&x.p, [1, vh, tp, C], d),
        &upload(&x.kdt, [1, vh, nb * kd, C], d),
        &upload(&x.gamma, [1, vh, tp, 1], d),
    )
    .expect("the blocks op takes these operands");
    (host(o), host(st))
}

/// [`on_card_raw`] with the outputs token-major, `[tp, vh, vd]`.
fn on_card(c: Case, s: &[f32], x: &Parts, d: &burn_tt::TtDevice) -> (Vec<f32>, Vec<f32>) {
    let Case { vh, vd, t, .. } = c;
    let tp = t.div_ceil(C) * C;
    let (o, st) = on_card_raw(c, s, x, d);
    let mut tm = vec![0f32; o.len()];
    for h in 0..vh {
        for r in 0..tp {
            tm[(r * vh + h) * vd..(r * vh + h + 1) * vd]
                .copy_from_slice(&o[(h * tp + r) * vd..(h * tp + r + 1) * vd]);
        }
    }
    (tm, st)
}

/// The worst ratio of the card's distance from the f64 recurrence to the bound over every head's
/// real rows' outputs and its state (at most 1 where it holds), and the largest error over the
/// largest value, outputs and state.
fn against(c: Case, s: &[f32], x: &Parts, card: &(Vec<f32>, Vec<f32>)) -> (f64, [f64; 2]) {
    let Case { vh, kd, vd, t, .. } = c;
    let (mut worst, mut rel) = (0f64, [0f64; 2]);
    for h in 0..vh {
        let (o, st) = recurrence(c, s, x, h);
        let o = Bounded {
            rows: t,
            cols: vd,
            v: o.v[..t * vd].to_vec(),
            e: o.e[..t * vd].to_vec(),
        };
        let got_o: Vec<f64> = (0..t)
            .flat_map(|r| {
                card.0[(r * vh + h) * vd..(r * vh + h + 1) * vd]
                    .iter()
                    .map(|&v| v as f64)
            })
            .collect();
        let got_s: Vec<f64> = card.1[h * kd * vd..(h + 1) * kd * vd]
            .iter()
            .map(|&v| v as f64)
            .collect();
        for (n, (b, got)) in [(&o, &got_o), (&st, &got_s)].into_iter().enumerate() {
            worst = worst.max(b.worst_against(got).0);
            let top = b.v.iter().fold(0f64, |m, v| m.max(v.abs()));
            let err =
                b.v.iter()
                    .zip(got)
                    .fold(0f64, |m, (e, g)| m.max((e - g).abs()));
            rel[n] = rel[n].max(err / top);
        }
    }
    (worst, rel)
}

const CASES: [Case; 3] = [
    Case {
        vh: 32,
        kh: 16,
        kd: 128,
        vd: 128,
        t: 64,
        fed: 61,
    },
    Case {
        vh: 3,
        kh: 1,
        kd: 64,
        vd: 32,
        t: 90,
        fed: 85,
    },
    Case {
        vh: 2,
        kh: 2,
        kd: 32,
        vd: 96,
        t: 40,
        fed: 37,
    },
];

#[test]
fn the_block_op_is_the_recurrence_within_its_bound() {
    with_device(config(), |d| {
        let _ = <TtBackend as Backend>::name(&d);
        for (n, &c) in CASES.iter().enumerate() {
            let x = inputs(c, 91 + n as u64, 0.5);
            let parts = wide(c, &x);
            let s = &x[0];
            let card = on_card(c, s, &parts, &d);
            let (w, [eo, es]) = against(c, s, &parts, &card);
            println!(
                "MEASURE {c:?}: worst {w:.3e} of the bound; error over the largest value: \
                 outputs {eo:.2e}, state {es:.2e}"
            );
            assert!(w <= 1.0, "{c:?}: {w} of the bound");

            // Negative controls: blocks 0 and 1 swapped in every operand, and head 0's `gamma` 1.
            let Case { vh, kd, t, .. } = c;
            let tp = t.div_ceil(C) * C;
            let nb = tp / C;
            let swap = |all: &[f32], width: usize, per: usize| {
                // `per` rows a block, `nb per` rows a head.
                let mut out = all.to_vec();
                for h in 0..vh {
                    let at = |b: usize| (h * nb * per + b * per) * width;
                    let (b0, b1) = (at(0), at(1));
                    out[b0..b0 + per * width].copy_from_slice(&all[b1..b1 + per * width]);
                    out[b1..b1 + per * width].copy_from_slice(&all[b0..b0 + per * width]);
                }
                out
            };
            let swapped = Parts {
                w: swap(&parts.w, kd, C),
                u: swap(&parts.u, c.vd, C),
                qg: swap(&parts.qg, kd, C),
                p: swap(&parts.p, C, C),
                kdt: swap(&parts.kdt, C, kd),
                gamma: swap(&parts.gamma, 1, C),
            };
            let bad = on_card(c, s, &swapped, &d);
            let (w, _) = against(c, s, &parts, &bad);
            println!("MEASURE {c:?}: two blocks out of order {w:.3e} of the bound");
            assert!(w > 1.0, "{c:?}: blocks out of order pass ({w})");
            let mut undecayed = parts.clone();
            undecayed.gamma[..tp].iter_mut().for_each(|g| *g = 1.0);
            let bad = on_card(c, s, &undecayed, &d);
            let (w, _) = against(c, s, &parts, &bad);
            println!("MEASURE {c:?}: head 0's gamma 1 {w:.3e} of the bound");
            assert!(w > 1.0, "{c:?}: gamma 1 passes ({w})");
        }
    });
}

fn native<const D: usize>(t: Tensor<TtBackend, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        TensorPrimitive::QFloat(_) => unreachable!("a float"),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// The parts as one input row: `w`, `u`, `qg`, `p`, `kdt`, `gamma`.
fn row(x: &Parts) -> Vec<f32> {
    [&x.w, &x.u, &x.qg, &x.p, &x.kdt, &x.gamma]
        .into_iter()
        .flat_map(|v| v.iter().copied())
        .collect()
}

#[test]
fn traced_the_op_writes_its_state_in_place_bit_for_bit() {
    with_device(config(), |d| {
        for (n, &c) in CASES.iter().enumerate() {
            let Case { vh, kd, vd, t, .. } = c;
            let nb = t.div_ceil(C);
            let tp = nb * C;
            let x = inputs(c, 131 + n as u64, 0.5);
            let chunks = [wide(c, &x), wide(c, &inputs(c, 141 + n as u64, 0.8))];
            let init = &x[0];
            // Eager: the chunks in turn from `init`.
            let mut eager = vec![];
            let mut s = init.clone();
            for part in &chunks {
                let (o, st) = on_card_raw(c, &s, part, &d);
                eager.push((bits(&o), bits(&st)));
                s = st;
            }
            // Traced: captured over a set whose state is the rule's, then replayed.
            let shape = [1, vh, kd, vd];
            let state = upload(&vec![0f32; vh * kd * vd], shape, &d);
            let st = native(state.clone());
            st.ensure_resident();
            let width = row(&chunks[0]).len();
            let input = upload(&row(&chunks[0]), [1, width], &d);
            let ip = native(input.clone());
            ip.ensure_resident();
            let mut set = SharedStateTraces::<usize>::new(vec![st]).unwrap();
            set.capture(0, &[&ip], || {
                let mut at = 0;
                let mut part = |len: usize, dims: [usize; 4]| {
                    let y = input.clone().slice([0..1, at..at + len]).reshape(dims);
                    at += len;
                    y
                };
                let w = part(vh * tp * kd, [1, vh, tp, kd]);
                let u = part(vh * tp * vd, [1, vh, tp, vd]);
                let qg = part(vh * tp * kd, [1, vh, tp, kd]);
                let p = part(vh * tp * C, [1, vh, tp, C]);
                let kdt = part(vh * nb * kd * C, [1, vh, nb * kd, C]);
                let gamma = part(vh * tp, [1, vh, tp, 1]);
                let (o, next) = burn_tt::delta_blocks(&state, &w, &u, &qg, &p, &kdt, &gamma)
                    .expect("the blocks op takes these operands");
                (vec![native(o)], vec![native(next)])
            })
            .unwrap();
            let start = native(upload(init, shape, &d));
            start.ensure_resident();
            set.write_state(&[start]).unwrap();
            for (i, part) in chunks.iter().enumerate() {
                let out = set
                    .get(0)
                    .unwrap()
                    .run(vec![InputPayload::F32(row(part))])
                    .unwrap();
                let o = match &out[0] {
                    burn_tt::OutputPayload::F32(v) => bits(v),
                    burn_tt::OutputPayload::Bits(b) => b.clone(),
                };
                let s = set.state()[0].download_device().to_vec::<f32>().unwrap();
                assert_eq!(o, eager[i].0, "{c:?} chunk {i}: the replayed outputs");
                assert_eq!(bits(&s), eager[i].1, "{c:?} chunk {i}: the replayed state");
            }
            let ops = set.get(0).unwrap().ops().unwrap();
            let count = |f: &dyn Fn(&str) -> bool| {
                ops.iter()
                    .flat_map(|o| o.what.split(" + "))
                    .filter(|w| f(w))
                    .count()
            };
            assert_eq!(
                count(&|w| w == "delta rule blocks gather"),
                1,
                "{c:?}: one op"
            );
            assert_eq!(
                count(&|w| w.starts_with("copy_into")),
                0,
                "{c:?}: the state written in place needs no write-back"
            );
            println!("MEASURE {c:?}: the traced chunk is {} ops", ops.len());
        }
    });
}

/// The card's largest error over the largest exact magnitude against the token-at-a-time rule in
/// f64, outputs and state, per head's worst.
fn relative_error(c: Case, x: &[Vec<f32>; 6], card: &(Vec<f32>, Vec<f32>)) -> (f64, f64) {
    let Case {
        vh, kh, kd, vd, t, ..
    } = c;
    let [s, q, k, v, g, beta] = x;
    let f = |x: &[f32]| x.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    let (mut eo, mut es) = (0f64, 0f64);
    for h in 0..vh {
        let kh_of = h / (vh / kh);
        let rows = |all: &[f32], heads: usize, which: usize, width: usize| -> Vec<f64> {
            (0..t)
                .flat_map(|r| f(&all[(r * heads + which) * width..(r * heads + which + 1) * width]))
                .collect()
        };
        let (o, s_after) = tt_models::delta_bound::sequential_head(
            &f(&s[h * kd * vd..(h + 1) * kd * vd]),
            &rows(q, kh, kh_of, kd),
            &rows(k, kh, kh_of, kd),
            &rows(v, vh, h, vd),
            &rows(g, vh, h, 1),
            &rows(beta, vh, h, 1),
            kd,
            vd,
        );
        let got_o: Vec<f64> = (0..t)
            .flat_map(|r| f(&card.0[(r * vh + h) * vd..(r * vh + h + 1) * vd]))
            .collect();
        let got_s = f(&card.1[h * kd * vd..(h + 1) * kd * vd]);
        let rel = |exact: &[f64], got: &[f64]| {
            let top = exact.iter().fold(0f64, |m, x| m.max(x.abs()));
            exact
                .iter()
                .zip(got)
                .fold(0f64, |m, (e, g)| m.max((e - g).abs()))
                / top
        };
        eo = eo.max(rel(&o, &got_o));
        es = es.max(rel(&s_after, &got_s));
    }
    (eo, es)
}

/// A measurement, not a gate (compute-bound-prefill Q3): the whole blocked rule on the card (the
/// wide part as batched ops, its `A`, `T`, `W`, `U` products `MatmulMode::Accurate`, then the block
/// op, `tt_models::qwen35::delta_rule_blocks`) against the token-at-a-time rule in f64, beside the
/// token op (`burn_tt::delta_rule`), at Qwen4's head shape (two value heads of one key head) over 64
/// rows, the last 3 padding, keys alike to several degrees, write strengths in `[0, 1)`, log decays
/// in `[-0.3, 0]` with one row's -30. `step341`'s probe measures the composed form the same way.
#[test]
#[ignore = "measurement probe: cargo test -p tt-tests --test step355_delta_blocks probe -- --ignored --nocapture"]
fn probe_the_blocked_rule_against_the_exact_rule() {
    with_device(config(), |d| {
        let c = Case {
            vh: 2,
            kh: 1,
            kd: 128,
            vd: 128,
            t: 64,
            fed: 61,
        };
        let Case {
            vh, kh, kd, vd, t, ..
        } = c;
        for mix in [0.0f32, 0.5, 0.8, 0.95] {
            let x = inputs(c, 78, mix);
            let [s, q, k, v, g, beta] = &x;
            let up = |s: &[f32]| upload(s, [1, vh, kd, vd], &d);
            let (q4, k4, v4) = (
                upload(q, [1, t, kh, kd], &d),
                upload(k, [1, t, kh, kd], &d),
                upload(v, [1, t, vh, vd], &d),
            );
            let (g3, b3) = (upload(g, [1, t, vh], &d), upload(beta, [1, t, vh], &d));
            let decay = g3.clone().exp();
            let (o, st) = burn_tt::delta_rule(&up(s), &q4, &k4, &v4, &decay, &b3)
                .expect("the one-op rule takes Qwen4's head shape");
            let token = relative_error(c, &x, &(host(o), host(st)));
            println!(
                "MEASURE keys alike {mix}: token op: outputs {:.2e}, state {:.2e}",
                token.0, token.1
            );
            // `delta_rule_blocks`' two parts, the op asked for by name (no composed stand-in).
            let w = tt_models::qwen35::delta_blocks_wide(q4, k4, v4, g3, b3);
            let (o, st) = burn_tt::delta_blocks(&up(s), &w.w, &w.u, &w.qg, &w.p, &w.kdt, &w.gamma)
                .expect("the blocks op takes the wide part's tensors");
            let e = relative_error(c, &x, &(host(o.swap_dims(1, 2)), host(st)));
            println!(
                "MEASURE keys alike {mix}: blocked (wide part + op): outputs {:.2e}, state {:.2e}",
                e.0, e.1
            );
            // The op alone, on the wide part computed in f64 (its own error beside the whole's).
            let parts = wide(c, &x);
            let e = relative_error(c, &x, &on_card(c, s, &parts, &d));
            println!(
                "MEASURE keys alike {mix}: op on the f64 wide part: outputs {:.2e}, state {:.2e}",
                e.0, e.1
            );
        }
    });
}

/// A measurement, not a gate (compute-bound-prefill Q3): the blocked rule's error against the
/// token-at-a-time rule in f64 for each way of computing the wide part's `A`, `T`, `W` and `U`:
/// their products `MatmulMode::Accurate` (about 75 ops each on the card), the fast products (one
/// op), or each operand split in two (`hi` 8 significant bits, `a b ~ hi_a hi_b + lo_a hi_b +
/// hi_a lo_b`, three fast products), with `T`'s power products on blocks of 16, 8, 4 or 2 rows
/// and merged above (`qwen35::unit_lower_inverse`). The case and inputs are
/// `probe_the_blocked_rule_against_the_exact_rule`'s.
#[test]
#[ignore = "measurement probe: cargo test -p tt-tests --test step355_delta_blocks probe_the_wide -- --ignored --nocapture"]
fn probe_the_wide_part_s_products() {
    type T4 = Tensor<TtBackend, 4>;
    fn split(x: T4) -> (T4, T4) {
        let c = x.clone() * 65537.0;
        let hi = c.clone() - (c - x.clone());
        (hi.clone(), x - hi)
    }
    let fast = |a: T4, b: T4| a.matmul(b);
    let accurate = |a: T4, b: T4| burn_tt::accurate_matmul(|| a.matmul(b));
    let halves = |a: T4, b: T4| {
        let ((ah, al), (bh, bl)) = (split(a), split(b));
        ah.clone().matmul(bh.clone()) + (al.matmul(bh) + ah.matmul(bl))
    };
    type Product<'a> = &'a dyn Fn(T4, T4) -> T4;
    let forms: [(&str, Product, usize); 9] = [
        ("accurate, leaves of 16", &accurate, 16),
        ("accurate, leaves of 4", &accurate, 4),
        ("fast, leaves of 16", &fast, 16),
        ("fast, leaves of 8", &fast, 8),
        ("fast, leaves of 4", &fast, 4),
        ("fast, leaves of 2", &fast, 2),
        ("split, leaves of 16", &halves, 16),
        ("split, leaves of 4", &halves, 4),
        ("split, leaves of 2", &halves, 2),
    ];
    with_device(config(), |d| {
        let c = Case {
            vh: 2,
            kh: 1,
            kd: 128,
            vd: 128,
            t: 64,
            fed: 61,
        };
        let Case {
            vh, kh, kd, vd, t, ..
        } = c;
        for mix in [0.0f32, 0.5, 0.8, 0.95] {
            let x = inputs(c, 78, mix);
            let [s, q, k, v, g, beta] = &x;
            for (name, product, leaf) in &forms {
                let w = tt_models::qwen35::delta_blocks_wide_with(
                    upload(q, [1, t, kh, kd], &d),
                    upload(k, [1, t, kh, kd], &d),
                    upload(v, [1, t, vh, vd], &d),
                    upload(g, [1, t, vh], &d),
                    upload(beta, [1, t, vh], &d),
                    *leaf,
                    product,
                );
                let (o, st) = burn_tt::delta_blocks(
                    &upload(s, [1, vh, kd, vd], &d),
                    &w.w,
                    &w.u,
                    &w.qg,
                    &w.p,
                    &w.kdt,
                    &w.gamma,
                )
                .expect("the blocks op takes the wide part's tensors");
                let e = relative_error(c, &x, &(host(o.swap_dims(1, 2)), host(st)));
                println!(
                    "MEASURE keys alike {mix}: {name}: outputs {:.2e}, state {:.2e}",
                    e.0, e.1
                );
            }
        }
    });
}
