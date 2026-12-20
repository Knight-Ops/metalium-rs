//! The chunkwise Gated DeltaNet delta rule as one fused op (`docs/plans/compute-bound-prefill.md`
//! Q3): `burn_tt::delta_wy`, each 32-row block's `(I + A) [W | U] = [beta K exp(G) | beta V]`
//! solved in F32 on the SFPU (`step400_unit_lower_solve`) and the recurrence `V' = U - W S`, `O =
//! Qg S + P V'`, `S = gamma S + Kd^T V'`, the state in L1 through every block.
//!
//! The claims:
//! - **The op, within its derived bound** (`tt_models::delta_bound::WyState`) of the f64 recurrence
//!   on the same operands, over Qwen4's `[128, 128]` heads and two shapes whose `kd` and `vd`
//!   differ. Controls outside it: a head's `gamma` 1, two blocks out of order, a block boundary
//!   dropped (a later block's `A` zero: its rows do not see one another).
//! - **Slices are bit for bit the whole.** A head's value columns as 1, 2 and 4 jobs give the same
//!   outputs and states, every bit. Control: two slices given each other's `U` columns do not.
//! - **Traced, in place, bit for bit** the eager op's outputs and states over two chunks.
//! - **The whole rule, within its derived bound** of the token-at-a-time rule in f64, `A`'s and
//!   `P`'s Matrix Unit products among its errors, growth through `(I + A)^-1` and across blocks in
//!   it (`delta_bound::wy_head`): unrelated and alike keys, decays near 0 and 1, write strengths 0
//!   and 1, zeros, values of `1e-12` to `1e12`. Four blocks (128 rows). Controls outside it: every
//!   log decay half again as large, the state dropped at the first block boundary. The bound is a
//!   worst case over the Matrix Unit's group alignment and, for alike keys over several blocks, wider than the values: there it says no
//!   more than "no gross error", and the measured error beside the token op's is the evidence.
//! - **The model's rule runs it**: `qwen35::delta_rule_blocks` is this op bit for bit.

use burn::tensor::{backend::Backend, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, SharedStateTraces, TileChoice, TtBackend, TtTensor};
use tt_kernels::delta_blocks::{sliced, slices, Block, Item};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::Spread;
use tt_models::delta_bound::{
    sequential_head, wy_head, wy_operands, Bounded, WyOperands, WyState, WyUnits,
};
use tt_models::qwen35::{delta_blocks_wide, delta_rule_blocks, delta_wy_wide};
use tt_tests::burn_device::{with_device, Config};

const C: usize = 32;

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Config::default()
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    vh: usize,
    kh: usize,
    kd: usize,
    vd: usize,
    t: usize,
    /// Rows past this are padding (log decay 0, write strength 0).
    fed: usize,
}

impl Case {
    fn nb(&self) -> usize {
        self.t.div_ceil(C)
    }
    fn tp(&self) -> usize {
        self.nb() * C
    }
}

/// What the inputs are like.
#[derive(Clone, Copy, Debug)]
struct Family {
    name: &'static str,
    /// How alike the keys are (0: unrelated, 1: one key).
    mix: f32,
    beta: [f32; 2],
    g: [f32; 2],
    /// The scale of the values and the state.
    scale: f32,
}

const UNRELATED: Family = Family {
    name: "unrelated keys",
    mix: 0.0,
    beta: [0.0, 1.0],
    g: [-0.3, 0.0],
    scale: 1.0,
};

const FAMILIES: [Family; 7] = [
    UNRELATED,
    Family {
        name: "alike keys, decay near 1",
        mix: 0.95,
        beta: [0.9, 1.0],
        g: [-0.02, 0.0],
        scale: 1.0,
    },
    Family {
        name: "one key, write strength 1, no decay",
        mix: 1.0,
        beta: [1.0, 1.0],
        g: [0.0, 0.0],
        scale: 1.0,
    },
    Family {
        name: "decay near 0",
        mix: 0.95,
        beta: [0.5, 1.0],
        g: [-60.0, -5.0],
        scale: 1.0,
    },
    Family {
        name: "nothing written",
        mix: 0.5,
        beta: [0.0, 0.0],
        g: [-0.3, 0.0],
        scale: 1.0,
    },
    Family {
        name: "large values",
        scale: 1e12,
        ..UNRELATED
    },
    Family {
        name: "small values",
        scale: 1e-12,
        ..UNRELATED
    },
];

fn uniform(seed: u64, n: usize, [lo, hi]: [f32; 2]) -> Vec<f32> {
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

/// The rule's inputs in the model's layouts: `s` `[vh, kd, vd]`, `q`, `k` `[t, kh, kd]`, `v`
/// `[t, vh, vd]`, `g`, `beta` `[t, vh]`.
#[derive(Clone)]
struct Inputs {
    s: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
}

fn inputs(c: Case, f: Family, seed: u64) -> Inputs {
    let Case {
        vh,
        kh,
        kd,
        vd,
        t,
        fed,
    } = c;
    let one = [-1.0, 1.0];
    let shared = uniform(seed + 9, kh * kd, one);
    let mut k = uniform(seed + 1, t * kh * kd, one);
    for (i, row) in k.chunks_mut(kd).enumerate() {
        let h = i % kh;
        row.iter_mut()
            .zip(&shared[h * kd..(h + 1) * kd])
            .for_each(|(a, b)| *a = (1.0 - f.mix) * *a + f.mix * b);
    }
    let mut x = Inputs {
        s: uniform(seed + 4, vh * kd * vd, [-0.3 * f.scale, 0.3 * f.scale]),
        q: unit_rows(uniform(seed, t * kh * kd, one), kd, (kd as f32).powf(-0.5)),
        k: unit_rows(k, kd, 1.0),
        v: uniform(seed + 3, t * vh * vd, [-f.scale, f.scale]),
        g: uniform(seed + 5, t * vh, f.g),
        beta: uniform(seed + 6, t * vh, f.beta),
    };
    // A row of zeros (its key written nowhere), and the padding.
    let zero = 7 * kh * kd;
    x.k[zero..zero + kh * kd].fill(0.0);
    x.g[fed * vh..].fill(0.0);
    x.beta[fed * vh..].fill(0.0);
    x
}

fn exact(rows: usize, cols: usize, v: impl Iterator<Item = f32>) -> Bounded {
    Bounded::exact(rows, cols, v.map(f64::from).collect())
}

/// Head `h`'s `[s, q, k, v, g, beta]`.
fn head(c: Case, x: &Inputs, h: usize) -> [Bounded; 6] {
    let Case {
        vh, kh, kd, vd, t, ..
    } = c;
    let kh_of = h / (vh / kh);
    let rows = |all: &[f32], heads: usize, which: usize, width: usize| {
        exact(
            t,
            width,
            (0..t).flat_map(|r| {
                all[(r * heads + which) * width..(r * heads + which + 1) * width].to_vec()
            }),
        )
    };
    [
        exact(kd, vd, x.s[h * kd * vd..(h + 1) * kd * vd].iter().copied()),
        rows(&x.q, kh, kh_of, kd),
        rows(&x.k, kh, kh_of, kd),
        rows(&x.v, vh, h, vd),
        rows(&x.g, vh, h, 1),
        rows(&x.beta, vh, h, 1),
    ]
}

/// The op's operands, F32, in its layouts: `a` `[vh, tp, 32]`, `rw`, `qg` `[vh, tp, kd]`, `ru`
/// `[vh, tp, vd]`, `p` `[vh, tp, 32]`, `kdt` `[vh, nb kd, 32]`, `gamma` `[vh, tp]`; and each
/// head's blocks as the f64 recurrence takes them (the same F32 values).
#[derive(Clone)]
struct Parts {
    a: Vec<f32>,
    rw: Vec<f32>,
    ru: Vec<f32>,
    qg: Vec<f32>,
    p: Vec<f32>,
    kdt: Vec<f32>,
    gamma: Vec<f32>,
    heads: Vec<Vec<WyOperands>>,
}

/// The operands in f64 from the inputs, then rounded to F32.
fn parts(c: Case, x: &Inputs) -> Parts {
    let mut out = Parts {
        a: vec![],
        rw: vec![],
        ru: vec![],
        qg: vec![],
        p: vec![],
        kdt: vec![],
        gamma: vec![],
        heads: vec![],
    };
    for h in 0..c.vh {
        let [_, q, k, v, g, beta] = head(c, x, h);
        let mut blocks = vec![];
        for start in (0..c.t).step_by(C) {
            let n = C.min(c.t - start);
            let rows = |x: &Bounded| {
                let mut v = x.rows_of(start, n).v;
                v.resize(C * x.cols, 0.0);
                Bounded::exact(C, x.cols, v)
            };
            let w = wy_operands(
                &rows(&q),
                &rows(&k),
                &rows(&v),
                &rows(&g),
                &rows(&beta),
                &WyUnits::F64,
            );
            let f32s = |b: &Bounded| {
                exact(
                    b.rows,
                    b.cols,
                    // The card reads a subnormal as a zero: give it one.
                    b.v.iter().map(|&v| {
                        let v = v as f32;
                        if v.is_subnormal() {
                            0.0
                        } else {
                            v
                        }
                    }),
                )
            };
            let w = WyOperands {
                a: f32s(&w.a),
                rw: f32s(&w.rw),
                ru: f32s(&w.ru),
                qg: f32s(&w.qg),
                p: f32s(&w.p),
                kdt: f32s(&w.kdt),
                gamma: f32s(&w.gamma),
            };
            let put = |to: &mut Vec<f32>, b: &Bounded| to.extend(b.v.iter().map(|&v| v as f32));
            put(&mut out.a, &w.a);
            put(&mut out.rw, &w.rw);
            put(&mut out.ru, &w.ru);
            put(&mut out.qg, &w.qg);
            put(&mut out.p, &w.p);
            put(&mut out.kdt, &w.kdt);
            out.gamma.extend([w.gamma.v[0] as f32; C]);
            blocks.push(w);
        }
        out.heads.push(blocks);
    }
    out
}

/// The worst ratio of `got`'s distance to twice the bound over every head's fed rows' outputs and
/// its state, and the largest error over the largest value, outputs and state. `got` is the
/// outputs `[vh, tp, vd]` and the state `[vh, kd, vd]`; `want` each head's, outputs of at least
/// `t` rows.
fn against(c: Case, want: &[(Bounded, Bounded)], got: &(Vec<f32>, Vec<f32>)) -> (f64, [f64; 2]) {
    let Case { kd, vd, t, .. } = c;
    let tp = c.tp();
    let (mut worst, mut rel) = (0f64, [0f64; 2]);
    for (h, (o, st)) in want.iter().enumerate() {
        let o = o.rows_of(0, t);
        let go = &got.0[h * tp * vd..(h * tp + t) * vd];
        let gs = &got.1[h * kd * vd..(h + 1) * kd * vd];
        for (n, (b, g)) in [(&o, go), (st, gs)].into_iter().enumerate() {
            let g: Vec<f64> = g.iter().map(|&v| f64::from(v)).collect();
            assert!(g.iter().all(|v| v.is_finite()), "head {h}: not finite");
            worst = worst.max(b.worst_against(&g).0);
            let top = b.v.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
            let off = b.v.iter().zip(&g);
            rel[n] = rel[n].max(off.fold(0f64, |m, (e, g)| m.max((e - g).abs())) / top);
        }
    }
    (worst, rel)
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

/// The op on the card from `s` over `x`: the outputs `[vh, tp, vd]` and the state.
fn on_card(c: Case, s: &[f32], x: &Parts, d: &burn_tt::TtDevice) -> (Vec<f32>, Vec<f32>) {
    let Case { vh, kd, vd, .. } = c;
    let (nb, tp) = (c.nb(), c.tp());
    let (o, st) = burn_tt::delta_wy(
        &upload(s, [1, vh, kd, vd], d),
        &upload(&x.a, [1, vh, tp, C], d),
        &upload(&x.rw, [1, vh, tp, kd], d),
        &upload(&x.ru, [1, vh, tp, vd], d),
        &upload(&x.qg, [1, vh, tp, kd], d),
        &upload(&x.p, [1, vh, tp, C], d),
        &upload(&x.kdt, [1, vh, nb * kd, C], d),
        &upload(&x.gamma, [1, vh, tp, 1], d),
    )
    .expect("the fused op takes these operands");
    (host(o), host(st))
}

const CASES: [Case; 3] = [
    Case {
        vh: 4,
        kh: 2,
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
fn the_op_is_the_recurrence_within_its_bound() {
    with_device(config(), |d| {
        let _ = <TtBackend as Backend>::name(&d);
        for (n, &c) in CASES.iter().enumerate() {
            let f = Family {
                mix: 0.5,
                ..UNRELATED
            };
            let x = inputs(c, f, 401 + n as u64);
            let x_parts = parts(c, &x);
            let want: Vec<(Bounded, Bounded)> = (0..c.vh)
                .map(|h| {
                    let mut st = WyState::exact(&head(c, &x, h)[0]);
                    let (mut v, mut e) = (vec![], vec![]);
                    for b in &x_parts.heads[h] {
                        let o = st.block(b, &WyUnits::CARD);
                        v.extend(o.v);
                        e.extend(o.e);
                    }
                    let o = Bounded {
                        rows: c.tp(),
                        cols: c.vd,
                        v,
                        e,
                    };
                    (o, st.bounded())
                })
                .collect();
            let card = on_card(c, &x.s, &x_parts, &d);
            let (w, [eo, es]) = against(c, &want, &card);
            println!(
                "MEASURE {c:?}: {w:.3} of twice the bound; error over the largest value: outputs \
                 {eo:.2e}, state {es:.2e}"
            );
            assert!(w <= 1.0, "{c:?}: {w} of the bound");

            let fails = |what: &str, bad: &Parts| {
                let (w, _) = against(c, &want, &on_card(c, &x.s, bad, &d));
                println!("MEASURE {c:?}: {what}: {w:.1} of twice the bound");
                assert!(w > 1.0, "{c:?}: {what} passes ({w})");
            };
            let mut bad = x_parts.clone();
            bad.gamma[..c.tp()].fill(1.0);
            fails("head 0's state not decayed", &bad);
            // Head 0's second block's rows blind to one another.
            let mut bad = x_parts.clone();
            bad.a[C * C..2 * C * C].fill(0.0);
            fails("head 0's second block's A zero", &bad);
            // Head 0's first two blocks in each other's place.
            let mut bad = x_parts.clone();
            let swap = |v: &mut Vec<f32>, block: usize| {
                let (a, b) = v.split_at_mut(block);
                a.swap_with_slice(&mut b[..block]);
            };
            swap(&mut bad.a, C * C);
            swap(&mut bad.rw, C * c.kd);
            swap(&mut bad.ru, C * c.vd);
            swap(&mut bad.qg, C * c.kd);
            swap(&mut bad.p, C * C);
            swap(&mut bad.kdt, C * c.kd);
            swap(&mut bad.gamma, C);
            fails("head 0's blocks out of order", &bad);
        }
    });
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
fn a_head_s_slices_are_the_whole_head_bit_for_bit() {
    let c = Case {
        vh: 2,
        kh: 1,
        kd: 128,
        vd: 128,
        t: 64,
        fed: 61,
    };
    let Case { vh, kd, vd, .. } = c;
    let (nb, tp) = (c.nb(), c.tp());
    let x = inputs(c, UNRELATED, 451);
    let p = parts(c, &x);
    tt_tests::backend::with_session(TileChoice::Count(8), |s| {
        let [ss, a, rw, ru, qg, pp, kdt] = [
            (&x.s, vh * kd, vd),
            (&p.a, vh * tp, C),
            (&p.rw, vh * tp, kd),
            (&p.ru, vh * tp, vd),
            (&p.qg, vh * tp, kd),
            (&p.p, vh * tp, C),
            (&p.kdt, vh * nb * kd, C),
        ]
        .map(|(v, r, w)| s.upload(v, r, w).unwrap());
        let gamma = s.upload(&p.gamma, vh * tp, 1).unwrap();
        let items: Vec<Item> = (0..vh)
            .map(|h| Item {
                s: [h * kd, 0],
                blocks: (0..nb)
                    .map(|b| {
                        let r = h * tp + b * C;
                        Block {
                            a: [r, 0],
                            w: [r, 0],
                            u: [r, 0],
                            qg: [r, 0],
                            p: [r, 0],
                            kdt: [(h * nb + b) * kd, 0],
                            gamma: [r, 0],
                            o: [r, 0],
                        }
                    })
                    .collect(),
            })
            .collect();
        // On `units` units, `items` of `width` columns a job before the session's own slicing.
        let mut run = |units: usize, items: &[Item], width: usize| {
            s.set_spread(Spread::Fixed(units));
            let (o, st) = s
                .delta_blocks_with(
                    [&ss, &rw, &ru, &qg, &pp, &kdt, &gamma],
                    Some(&a),
                    None,
                    items,
                    [vh * tp, vd],
                    [kd, width],
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                    1 << 40,
                )
                .unwrap();
            let st = st.expect("a new state");
            let got = (
                bits(&s.download(&o).unwrap()),
                bits(&s.download(&st).unwrap()),
            );
            s.free(o).unwrap();
            s.free(st).unwrap();
            got
        };
        assert_eq!(slices(vh, [kd, vd], 2), 1);
        let whole = run(2, &items, vd);
        for (units, n) in [(4, 2), (8, 4)] {
            assert_eq!(slices(vh, [kd, vd], units), n, "{units} units");
            let got = run(units, &items, vd);
            assert_eq!(got.0, whole.0, "{n} slices: the outputs");
            assert_eq!(got.1, whole.1, "{n} slices: the state");
        }
        // Sliced by hand, the same; and the first head's two slices with each other's `U`.
        let mut by_hand = sliced(&items, vd, 2);
        assert!(run(4, &by_hand, vd / 2) == whole, "sliced by hand");
        for b in 0..nb {
            let u = by_hand[0].blocks[b].u;
            by_hand[0].blocks[b].u = by_hand[1].blocks[b].u;
            by_hand[1].blocks[b].u = u;
        }
        let bad = run(4, &by_hand, vd / 2);
        assert!(bad.0 != whole.0, "slices with each other's U: the outputs");
        assert!(bad.1 != whole.1, "slices with each other's U: the state");
    });
}

fn native<const D: usize>(t: Tensor<TtBackend, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        TensorPrimitive::QFloat(_) => unreachable!("a float"),
    }
}

#[test]
fn traced_the_op_writes_its_state_in_place_bit_for_bit() {
    with_device(config(), |d| {
        let c = Case {
            vh: 2,
            kh: 1,
            kd: 128,
            vd: 128,
            t: 64,
            fed: 61,
        };
        let Case { vh, kd, vd, .. } = c;
        let (nb, tp) = (c.nb(), c.tp());
        let x = inputs(c, UNRELATED, 461);
        let chunks = [parts(c, &x), parts(c, &inputs(c, FAMILIES[1], 462))];
        let row = |x: &Parts| {
            [&x.a, &x.rw, &x.ru, &x.qg, &x.p, &x.kdt, &x.gamma]
                .into_iter()
                .flatten()
                .copied()
                .collect::<Vec<f32>>()
        };
        let mut eager = vec![];
        let mut s = x.s.clone();
        for part in &chunks {
            let (o, st) = on_card(c, &s, part, &d);
            eager.push((bits(&o), bits(&st)));
            s = st;
        }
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
            let mut part = |dims: [usize; 4]| {
                let len: usize = dims.iter().product();
                let y = input.clone().slice([0..1, at..at + len]).reshape(dims);
                at += len;
                y
            };
            let a = part([1, vh, tp, C]);
            let rw = part([1, vh, tp, kd]);
            let ru = part([1, vh, tp, vd]);
            let qg = part([1, vh, tp, kd]);
            let p = part([1, vh, tp, C]);
            let kdt = part([1, vh, nb * kd, C]);
            let gamma = part([1, vh, tp, 1]);
            let (o, next) = burn_tt::delta_wy(&state, &a, &rw, &ru, &qg, &p, &kdt, &gamma)
                .expect("the fused op takes these operands");
            (vec![native(o)], vec![native(next)])
        })
        .unwrap();
        let start = native(upload(&x.s, shape, &d));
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
            assert_eq!(o, eager[i].0, "chunk {i}: the replayed outputs");
            assert_eq!(bits(&s), eager[i].1, "chunk {i}: the replayed state");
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
            "one op: {ops:?}"
        );
        assert_eq!(
            count(&|w| w.starts_with("copy_into")),
            0,
            "the state written in place needs no write-back"
        );
    });
}

/// The model's tensors on the card: `s`, then `q`, `k`, `v`, `g`, `beta`.
#[allow(clippy::type_complexity)]
fn tensors(
    c: Case,
    x: &Inputs,
    d: &burn_tt::TtDevice,
) -> (
    Tensor<TtBackend, 4>,
    [Tensor<TtBackend, 4>; 3],
    [Tensor<TtBackend, 3>; 2],
) {
    let Case {
        vh, kh, kd, vd, t, ..
    } = c;
    (
        upload(&x.s, [1, vh, kd, vd], d),
        [
            upload(&x.q, [1, t, kh, kd], d),
            upload(&x.k, [1, t, kh, kd], d),
            upload(&x.v, [1, t, vh, vd], d),
        ],
        [upload(&x.g, [1, t, vh], d), upload(&x.beta, [1, t, vh], d)],
    )
}

/// The whole fused rule on the card: the outputs `[vh, tp, vd]` and the state.
fn whole(c: Case, x: &Inputs, d: &burn_tt::TtDevice) -> (Vec<f32>, Vec<f32>) {
    let (s, [q, k, v], [g, beta]) = tensors(c, x, d);
    let w = delta_wy_wide(q, k, v, g, beta);
    let (o, st) = burn_tt::delta_wy(&s, &w.a, &w.rw, &w.ru, &w.qg, &w.p, &w.kdt, &w.gamma)
        .expect("the fused op takes the wide part's tensors");
    (host(o), host(st))
}

#[test]
fn the_whole_rule_is_the_token_rule_within_its_bound() {
    with_device(config(), |d| {
        let c = Case {
            vh: 2,
            kh: 1,
            kd: 128,
            vd: 128,
            // Four blocks: the whole-model gate's prompts are one block each
            // (`silicon_tp_qwen4`), so state carried from block to block is proved here.
            t: 128,
            fed: 125,
        };
        let Case { vh, kd, vd, t, .. } = c;
        let tp = c.tp();
        for (n, &f) in FAMILIES.iter().enumerate() {
            let x = inputs(c, f, 471 + 10 * n as u64);
            let want: Vec<(Bounded, Bounded)> = (0..vh)
                .map(|h| {
                    let [s, q, k, v, g, b] = head(c, &x, h);
                    let (o, st) = wy_head(&s, &q, &k, &v, &g, &b, C, &WyUnits::CARD);
                    // The bound is about the token rule's own value.
                    let (so, ss) = sequential_head(&s.v, &q.v, &k.v, &v.v, &g.v, &b.v, kd, vd);
                    (Bounded { v: so, ..o }, Bounded { v: ss, ..st })
                })
                .collect();
            let card = whole(c, &x, &d);
            let (w, [eo, es]) = against(c, &want, &card);
            let widest = |i: usize| {
                want.iter()
                    .map(|b| {
                        let b = [&b.0, &b.1][i];
                        let top = b.v.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
                        b.e.iter().copied().fold(0f64, f64::max) / top
                    })
                    .fold(0f64, f64::max)
            };
            println!(
                "MEASURE {}: fused: outputs {eo:.2e} (bound {:.2e}), state {es:.2e} (bound {:.2e}), \
                 {w:.4} of twice the bound",
                f.name,
                widest(0),
                widest(1)
            );
            assert!(w <= 1.0, "{}: {w} of the bound", f.name);

            // What runs today, for the measurement: the products' form and the token op.
            let heads_first = |o: Vec<f32>| {
                let mut out = vec![0f32; vh * tp * vd];
                for h in 0..vh {
                    for r in 0..t {
                        out[(h * tp + r) * vd..(h * tp + r + 1) * vd]
                            .copy_from_slice(&o[(r * vh + h) * vd..(r * vh + h + 1) * vd]);
                    }
                }
                out
            };
            let (s, [q, k, v], [g, beta]) = tensors(c, &x, &d);
            let y = delta_blocks_wide(q.clone(), k.clone(), v.clone(), g.clone(), beta.clone());
            let (o, st) = burn_tt::delta_blocks(&s, &y.w, &y.u, &y.qg, &y.p, &y.kdt, &y.gamma)
                .expect("the blocks op takes the wide part's tensors");
            let (_, [eo, es]) = against(c, &want, &(host(o), host(st)));
            println!(
                "MEASURE {}: products: outputs {eo:.2e}, state {es:.2e}",
                f.name
            );
            let (o, st) = burn_tt::delta_rule(&s, &q, &k, &v, &g.clone().exp(), &beta)
                .expect("the token op takes Qwen4's heads");
            let (_, [eo, es]) = against(c, &want, &(heads_first(host(o)), host(st)));
            println!(
                "MEASURE {}: token op: outputs {eo:.2e}, state {es:.2e}",
                f.name
            );

            if n != 0 {
                continue;
            }
            // The model's own rule is this op, bit for bit.
            let mut st = s.clone();
            let o = delta_rule_blocks(&mut st, q, k, v, g, beta);
            let fed = |o: &[f32]| {
                (0..vh)
                    .flat_map(|h| bits(&o[h * tp * vd..(h * tp + t) * vd]))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                fed(&heads_first(host(o))),
                fed(&card.0),
                "the model's outputs"
            );
            assert_eq!(bits(&host(st)), bits(&card.1), "the model's state");

            // Controls: every log decay half again as large, and the second block from the
            // state the chunk began with.
            let mut off = x.clone();
            off.g.iter_mut().for_each(|g| *g *= 1.5);
            let (w, _) = against(c, &want, &whole(c, &off, &d));
            println!(
                "MEASURE {}: a wrong decay {w:.3} of twice the bound",
                f.name
            );
            assert!(w > 1.0, "a wrong decay passes ({w})");
            let one = Case { t: C, fed: C, ..c };
            let rows = |v: &[f32], width: usize| v[C * width..2 * C * width].to_vec();
            let second = Inputs {
                s: x.s.clone(),
                q: rows(&x.q, c.kh * kd),
                k: rows(&x.k, c.kh * kd),
                v: rows(&x.v, vh * vd),
                g: rows(&x.g, vh),
                beta: rows(&x.beta, vh),
            };
            let (o, _) = whole(one, &second, &d);
            let mut dropped = card.clone();
            for h in 0..vh {
                dropped.0[(h * tp + C) * vd..(h * tp + 2 * C) * vd]
                    .copy_from_slice(&o[h * C * vd..(h + 1) * C * vd]);
            }
            let (w, _) = against(c, &want, &dropped);
            println!(
                "MEASURE {}: the state dropped at the block boundary {w:.3} of twice the bound",
                f.name
            );
            assert!(w > 1.0, "a dropped block boundary passes ({w})");
        }
    });
}
