//! The Gated DeltaNet's delta rule chunkwise on the card (`docs/learnings/failed-approaches.md`): the
//! WY form (`tt_models::qwen35::delta_rule_chunkwise`, composed of Burn ops) run on `TtBackend`
//! for a toy's heads (4 value heads of 2 key heads, `[32, 32]` states) and Qwen4's head shape
//! (`[128, 128]`, 2 of 1), 16 tokens with the last two padding (log decay 0, write strength 0),
//! one row's decay near `exp`'s floor, write strengths 0 and 1, blocks of 4, 7 and 16.
//!
//! The claims:
//! - **It routes:** every op the form needs runs on the card (masks and identity made from
//!   `arange`, the F32 scan, batched `[c, c]` products); a refusal fails the gate by name.
//! - **No gross error:** every output and the state after lie within the rigorous bound of the
//!   exact value with the card's units (`Units::CARD_HIFI4`). That bound is wide: the Matrix Unit's
//!   worst-case group quantum (`2^-8` of a product's term sum) compounded through ~10 chained
//!   products with cancellation puts its median at 1-4x the value itself, while the card's error is
//!   ~0.1% (2026-12-16, ttsim). So it is no resolution claim and has no negative control here.
//!
//! What establishes the form: the algorithm against the token-at-a-time rule within flex's tight
//! bound, with its negative controls (`qwen35::chunkwise_tests`); each op's own gate (ADR 0008:
//! an op within its oracle's bound); the whole model against HuggingFace on the card
//! (`silicon_tp_qwen4`, its thresholds).

use burn::tensor::{backend::Backend, Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_models::delta_bound::{chunkwise_head, Bounded, Head, Units};
use tt_models::qwen35::delta_rule_chunkwise;
use tt_tests::burn_device::{with_device, Config};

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
    /// Rows past this are padding.
    fed: usize,
}

const CASES: [Case; 2] = [
    Case {
        vh: 4,
        kh: 2,
        kd: 32,
        vd: 32,
        t: 16,
        fed: 14,
    },
    Case {
        vh: 2,
        kh: 1,
        kd: 128,
        vd: 128,
        t: 16,
        fed: 14,
    },
];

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
/// `[t, kh, kd]`, `v` `[t, vh, vd]`, `g`, `beta` `[t, vh]`.
fn inputs(c: Case, seed: u64) -> [Vec<f32>; 6] {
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
    let k = unit_rows(uniform(seed + 1, t * kh * kd, -1.0, 1.0), kd, 1.0);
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

/// The card's outputs `[t, vh, vd]` and state `[vh, kd, vd]`.
fn on_card(
    c: Case,
    x: &[Vec<f32>; 6],
    block: usize,
    d: &burn_tt::TtDevice,
) -> (Vec<f32>, Vec<f32>) {
    let Case {
        vh, kh, kd, vd, t, ..
    } = c;
    let [s, q, k, v, g, beta] = x;
    let mut s = upload(s, [1, vh, kd, vd], d);
    let out = delta_rule_chunkwise(
        &mut s,
        upload(q, [1, t, kh, kd], d),
        upload(k, [1, t, kh, kd], d),
        upload(v, [1, t, vh, vd], d),
        upload(g, [1, t, vh], d),
        upload(beta, [1, t, vh], d),
        block,
    );
    (host(out), host(s))
}

/// The worst ratio of the card's distance from the exact value to the bound, over every head's
/// outputs and state (at most 1 where the bound holds).
fn worst(c: Case, x: &[Vec<f32>; 6], card: &(Vec<f32>, Vec<f32>), block: usize) -> f64 {
    let Case {
        vh, kh, kd, vd, t, ..
    } = c;
    let [s, q, k, v, g, beta] = x;
    let f = |x: &[f32]| x.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
    let mut worst = 0f64;
    for h in 0..vh {
        let kh_of = h / (vh / kh);
        let rows = |all: &[f32], heads: usize, which: usize, width: usize| -> Vec<f64> {
            (0..t)
                .flat_map(|r| f(&all[(r * heads + which) * width..(r * heads + which + 1) * width]))
                .collect()
        };
        let head = Head {
            s: Bounded::exact(kd, vd, f(&s[h * kd * vd..(h + 1) * kd * vd])),
            q: Bounded::exact(t, kd, rows(q, kh, kh_of, kd)),
            k: Bounded::exact(t, kd, rows(k, kh, kh_of, kd)),
            v: Bounded::exact(t, vd, rows(v, vh, h, vd)),
            g: Bounded::exact(t, 1, rows(g, vh, h, 1)),
            beta: Bounded::exact(t, 1, rows(beta, vh, h, 1)),
        };
        let (o, s_after) = chunkwise_head(&head, block, 0, Units::CARD_HIFI4);
        let got_o: Vec<f64> = (0..t)
            .flat_map(|r| f(&card.0[(r * vh + h) * vd..(r * vh + h + 1) * vd]))
            .collect();
        let got_s = f(&card.1[h * kd * vd..(h + 1) * kd * vd]);
        worst = worst
            .max(o.worst_against(&got_o).0)
            .max(s_after.worst_against(&got_s).0);
    }
    worst
}

#[test]
fn the_chunkwise_rule_on_the_card_is_within_its_bound() {
    with_device(config(), |d| {
        let _ = <TtBackend as Backend>::name(&d);
        for (n, &c) in CASES.iter().enumerate() {
            let x = inputs(c, 41 + n as u64);
            for block in [4usize, 7, 16] {
                let card = on_card(c, &x, block, &d);
                let w = worst(c, &x, &card, block);
                println!("MEASURE {c:?} block {block}: worst {w:.3e} of the bound");
                assert!(w <= 1.0, "{c:?} block {block}: {w} of the bound");
            }
        }
    });
}

/// Keys alike to `cos` (each the unit sum of a shared direction and its own), write strengths
/// in `[0.5, 1)`, log decays in `[-0.1, 0]`: where the WY form's `T` is least well conditioned.
fn alike_inputs(c: Case, seed: u64, mix: f32) -> [Vec<f32>; 6] {
    let [s, q, k, v, _, _] = inputs(c, seed);
    let Case { vh, kh, kd, t, .. } = c;
    let shared = uniform(seed + 9, kh * kd, -1.0, 1.0);
    let k: Vec<f32> = k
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
    let g = uniform(seed + 5, t * vh, -0.1, 0.0);
    let beta = uniform(seed + 6, t * vh, 0.5, 1.0);
    [s, q, k, v, g, beta]
}

/// The card's largest error over the largest exact magnitude, outputs and state, per head's worst.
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
        let head = Head {
            s: f(&s[h * kd * vd..(h + 1) * kd * vd]),
            q: rows(q, kh, kh_of, kd),
            k: rows(k, kh, kh_of, kd),
            v: rows(v, vh, h, vd),
            g: rows(g, vh, h, 1),
            beta: rows(beta, vh, h, 1),
        };
        let (o, s_after) = tt_models::delta_bound::sequential_head(&head, [kd, vd]);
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

/// A measurement, not a gate (`docs/learnings/prefill-prior-art.md` section 1): the WY form with every product in
/// `MatmulMode::Accurate` (integer slices on the Matrix Unit, no group-adder rounding), at blocks of
/// 16, 32 and 64 over 64 tokens at Qwen4's head shape, keys alike to several degrees, beside the
/// token-at-a-time op and the fast products at 16. Does a block of 64 come within the token op's
/// error once the products don't round each group of 8 to 10 bits?
#[test]
#[ignore = "measurement probe: cargo test -p tt-tests --test step341_chunkwise_delta_rule probe_accurate -- --ignored --nocapture"]
fn probe_accurate_products_at_large_blocks() {
    with_device(config(), |d| {
        let c = Case {
            t: 64,
            fed: 61,
            ..CASES[1]
        };
        let Case {
            vh, kh, kd, vd, t, ..
        } = c;
        for mix in [0.0f32, 0.5, 0.8, 0.95] {
            let x = alike_inputs(c, 78, mix);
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
            let fast = relative_error(c, &x, &on_card(c, &x, 16, &d));
            println!(
                "MEASURE keys alike {mix}: WY 16 fast: outputs {:.2e}, state {:.2e}",
                fast.0, fast.1
            );
            for block in [16usize, 32, 64] {
                let mut st = up(s);
                let o = burn_tt::accurate_matmul(|| {
                    tt_models::qwen35::delta_rule_chunkwise(
                        &mut st,
                        q4.clone(),
                        k4.clone(),
                        v4.clone(),
                        g3.clone(),
                        b3.clone(),
                        block,
                    )
                });
                let e = relative_error(c, &x, &(host(o), host(st)));
                println!(
                    "MEASURE keys alike {mix}: WY {block} accurate: outputs {:.2e}, state {:.2e}",
                    e.0, e.1
                );
            }
        }
    });
}

/// A measurement, not a gate: the card's error against the exact rule for the token-at-a-time op,
/// the WY form at blocks of 16, 8, 4 and 2, and at 8 with each product split (`a = hi + lo`, `hi`
/// 8 significant bits, `a b ~ hi_a hi_b + lo_a hi_b + hi_a lo_b`), keys alike to several degrees.
/// On ttsim (2026-12-17), error over the largest exact value at keys alike to cos 0.5-0.95,
/// outputs / state: token op 1.4-1.7e-3 / 1.9-2.3e-3; blocks of 2 1.9-2.4e-3 / 2.3-2.5e-3; 4
/// 1.9-2.6e-3 / 3.2-4.5e-3; 8 0.9-1.2e-2 / 2.2-2.7e-2; 8 split 1.3-2.3e-3 / 3.3-5.2e-3; 16
/// 0.30-0.32 / 0.69-0.72. With unrelated keys every form is within 1-3e-3. The card's products
/// align each group of 8 terms to 10 bits below its largest, and `T = (I + A)^-1` of alike keys
/// grows with the block: hence Qwen4's block of 4 (`qwen4::model::DELTA_BLOCK`).
#[test]
#[ignore = "measurement probe: cargo test -p tt-tests --test step341_chunkwise_delta_rule -- --ignored --nocapture"]
fn probe_the_card_error_of_each_form() {
    // Veltkamp's split: `hi` keeps the top 8 bits of `x`'s significand (exact in a product's
    // operand format), `lo = x - hi` exactly.
    fn split(x: Tensor<TtBackend, 4>) -> (Tensor<TtBackend, 4>, Tensor<TtBackend, 4>) {
        let c = x.clone() * 65537.0;
        let hi = c.clone() - (c - x.clone());
        (hi.clone(), x - hi)
    }
    with_device(config(), |d| {
        let c = CASES[1];
        let Case {
            vh, kh, kd, vd, t, ..
        } = c;
        for mix in [0.0f32, 0.5, 0.8, 0.95] {
            let x = alike_inputs(c, 77, mix);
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
            let mut forms = vec![];
            for block in [16usize, 8, 4, 2] {
                let e = relative_error(c, &x, &on_card(c, &x, block, &d));
                println!(
                    "MEASURE keys alike {mix}: WY {block}: outputs {:.2e}, state {:.2e}",
                    e.0, e.1
                );
            }
            let mut st = up(s);
            let o = tt_models::qwen35::delta_rule_chunkwise_with(
                &mut st,
                q4.clone(),
                k4.clone(),
                v4.clone(),
                g3.clone(),
                b3.clone(),
                8,
                |a, b| {
                    let ((ah, al), (bh, bl)) = (split(a), split(b));
                    ah.clone().matmul(bh.clone()) + (al.matmul(bh) + ah.matmul(bl))
                },
            );
            forms.push(("WY 8 split", relative_error(c, &x, &(host(o), host(st)))));
            for (name, (eo, es)) in forms {
                println!("MEASURE keys alike {mix}: {name}: outputs {eo:.2e}, state {es:.2e}");
            }
        }
    });
}
