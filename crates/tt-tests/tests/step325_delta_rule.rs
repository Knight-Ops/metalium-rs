//! The Gated DeltaNet's delta rule as one op (`docs/plans/qwen4-loop.md` section 6.4, slice A):
//! a decode step's rule for every value head, each head's recurrent state read into L1 once,
//! carried through the rule's steps there and written back once (`tt_kernels::delta_rule`,
//! `burn_tt::delta_rule`), where the composition (`tt_models::qwen35::delta_rule_composed`) takes
//! ~13 ops and widens the key heads first.
//!
//! The claims, over Qwen4's and Qwen3.5-4B's heads (32 value heads of 16 key heads, `[128, 128]`
//! states), heads not widened (4 of 4, `[64, 32]`) and three value heads a key head (`[32, 96]`),
//! three tokens a run, the state carried:
//! - **An exact model:** every head's state is what the SFPU interpreter (`sfpu::ops::reference_op`:
//!   the decay, `v - k S`, the write strength, the update's add) and the Matrix Unit's measured
//!   group adder (`tt_tests::matrix_unit::dot`: `k S`, `k^T d`) compute, bit for bit, token after
//!   token; every output `q S` within the group adder's derived bound of the exact dot of its TF32
//!   operands (the model itself is a few ulps off a `[1, 128]` row's product: 65-69 of 128 outputs
//!   of a plain product on ttsim).
//! - **Bit for bit the composition**, on `TtBackend` and on `Tt` (burn-fusion, the op a custom op in
//!   its stream), with signed zeros and subnormals in the state.
//! - **Traced, in place:** the op writes the state the capture owns (no write-back `copy_into`), one
//!   op a step against the composition's 12-16 (`MEASURE`), its replays the eager op's steps and
//!   their states the exact model's.
//!
//! **Negative control:** the op with one head's decay one ulp off leaves that head's state
//! different from the composition's, so equal bits above say each head took its own decay.

use burn::tensor::{backend::Backend, DType, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, SharedStateTraces, TileChoice, Tt, TtBackend, TtTensor};
use tt_kernels::sfpu::ops::{reference_op, Broadcast};
use tt_kernels::trace::OpRecord;
use tt_models::generate::TracedBackend;
use tt_models::qwen35::delta_rule_composed;
use tt_tests::burn_device::{with_device, Config};
use tt_tests::matrix_unit::{dot, MEASURED};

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
}

const CASES: [Case; 3] = [
    Case {
        vh: 32,
        kh: 16,
        kd: 128,
        vd: 128,
    },
    Case {
        vh: 4,
        kh: 4,
        kd: 64,
        vd: 32,
    },
    Case {
        vh: 6,
        kh: 2,
        kd: 32,
        vd: 96,
    },
];

/// One token's operands, row-major: `q` and `k` `[kh, kd]`, `v` `[vh, vd]`, `decay` and `beta`
/// `[vh]`.
#[derive(Clone, Debug)]
struct Token {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    decay: Vec<f32>,
    beta: Vec<f32>,
}

/// `n` values in `[lo, hi)` from `seed` (splitmix64).
fn uniform(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            lo + (hi - lo) * ((z >> 40) as f32 / (1u64 << 24) as f32)
        })
        .collect()
}

/// Each `kd` run of `x` scaled to unit length, as the model's L2 norms leave `q` and `k`.
fn unit_rows(mut x: Vec<f32>, kd: usize) -> Vec<f32> {
    for row in x.chunks_mut(kd) {
        let n = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        row.iter_mut().for_each(|v| *v /= n);
    }
    x
}

fn tokens(case: Case, seed: u64, n: usize) -> Vec<Token> {
    let Case { vh, kh, kd, vd } = case;
    (0..n as u64)
        .map(|i| {
            let s = seed * 101 + i * 7;
            Token {
                q: unit_rows(uniform(s, kh * kd, -1.0, 1.0), kd)
                    .iter()
                    .map(|x| x / (kd as f32).sqrt())
                    .collect(),
                k: unit_rows(uniform(s + 1, kh * kd, -1.0, 1.0), kd),
                v: uniform(s + 2, vh * vd, -1.0, 1.0),
                decay: uniform(s + 3, vh, 0.6, 1.0),
                beta: uniform(s + 4, vh, 0.0, 1.0),
            }
        })
        .collect()
}

/// A state `[vh, kd, vd]` of values in `[-0.5, 0.5)`; with `specials`, signed zeros and
/// subnormals among them.
fn state(case: Case, seed: u64, specials: bool) -> Vec<f32> {
    let mut s = uniform(seed, case.vh * case.kd * case.vd, -0.5, 0.5);
    if specials {
        for (i, x) in s.iter_mut().enumerate() {
            match i % 97 {
                0 => *x = -0.0,
                1 => *x = 0.0,
                2 => *x = f32::from_bits(0x0000_1234),
                3 => *x = -f32::from_bits(0x0040_0000),
                _ => {}
            }
        }
    }
    s
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn upload<B: Backend, const D: usize>(v: &[f32], shape: [usize; D], d: &B::Device) -> Tensor<B, D> {
    Tensor::<B, D>::from_data(TensorData::new(v.to_vec(), shape), (d, DType::F32))
}

fn host<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

/// The token's operands as the model's tensors.
fn operands<B: Backend>(case: Case, x: &Token, d: &B::Device) -> [Tensor<B, 4>; 3] {
    let Case { vh, kh, kd, vd } = case;
    [
        upload(&x.q, [1, 1, kh, kd], d),
        upload(&x.k, [1, 1, kh, kd], d),
        upload(&x.v, [1, 1, vh, vd], d),
    ]
}

/// What a run of tokens left: each token's output and state.
#[derive(Debug, Default, PartialEq)]
struct Run {
    outs: Vec<Vec<u32>>,
    states: Vec<Vec<u32>>,
}

/// The tokens eagerly from `init`, by the one op (`one`) or the composition. With `nudge`, head
/// 0's decay one ulp up (the negative control).
fn eager<B: Backend>(
    case: Case,
    d: &B::Device,
    init: &[f32],
    xs: &[Token],
    one: bool,
    nudge: bool,
) -> Run {
    let Case { vh, kd, vd, .. } = case;
    let mut s = upload::<B, 4>(init, [1, vh, kd, vd], d);
    let mut run = Run::default();
    for x in xs {
        let [q, k, v] = operands::<B>(case, x, d);
        let mut decay = x.decay.clone();
        if nudge {
            decay[0] = f32::from_bits(decay[0].to_bits() + 1);
        }
        let decay = upload::<B, 3>(&decay, [1, 1, vh], d);
        let beta = upload::<B, 3>(&x.beta, [1, 1, vh], d);
        let out = if one {
            let (out, next) = burn_tt::delta_rule(&s, &q, &k, &v, &decay, &beta)
                .expect("the one op takes these operands");
            s = next;
            out
        } else {
            delta_rule_composed(&mut s, q, k, v, decay, beta)
        };
        run.outs.push(bits(&host(out)));
        run.states.push(bits(&host(s.clone())));
    }
    run
}

/// The exact model of one token's state update for every head: the SFPU interpreter for the
/// element-wise steps (the decay, `v - k S`, the write strength, the update's add) and the
/// measured group adder for `k S` and `k^T d` (`K` = 1: one exact product a datum). `k S`'s model
/// is within a few ulps of the card's on a `[1, 128]` row (2026-12-15: 65-69 of 128 outputs of a
/// plain product differ by 1-4 ulps on ttsim), which `v - k S` absorbs at these magnitudes; the
/// state is compared bit for bit and the outputs within a derived bound
/// ([`outputs_within_bound`]).
fn exact_state(case: Case, s: &[f32], x: &Token) -> Vec<f32> {
    use tt_kernels::kind::{ADD, MUL, SUB};
    let Case { vh, kh, kd, vd } = case;
    let mut next = Vec::with_capacity(s.len());
    let col = |m: &[f32], c: usize| -> Vec<f32> { (0..kd).map(|r| m[r * vd + c]).collect() };
    for h in 0..vh {
        let k = &x.k[h / (vh / kh) * kd..][..kd];
        let state = &s[h * kd * vd..][..kd * vd];
        let decay = vec![x.decay[h]; kd];
        let s1 = reference_op(MUL, [0.0; 2], Broadcast::Col, &[state, &decay], kd, vd);
        let p: Vec<f32> = (0..vd).map(|c| dot(k, &col(&s1, c), MEASURED).0).collect();
        let d0 = reference_op(
            SUB,
            [0.0; 2],
            Broadcast::None,
            &[&x.v[h * vd..][..vd], &p],
            1,
            vd,
        );
        let d = reference_op(MUL, [0.0; 2], Broadcast::Col, &[&d0, &[x.beta[h]]], 1, vd);
        let outer: Vec<f32> = (0..kd * vd)
            .map(|i| dot(&[k[i / vd]], &[d[i % vd]], MEASURED).0)
            .collect();
        next.extend(reference_op(
            ADD,
            [0.0; 2],
            Broadcast::None,
            &[&s1, &outer],
            kd,
            vd,
        ));
    }
    next
}

/// `x` with its mantissa cut to `bits` (TF32 in `SrcB`: 10; in `SrcA`, whose bit 13 no fidelity
/// phase reads: 9).
fn cut(x: f32, bits: u32) -> f64 {
    f64::from(f32::from_bits(x.to_bits() & !((1u32 << (23 - bits)) - 1)))
}

/// Every head's `o = q S` from the card against the exact dot of its operands as the Matrix Unit
/// reads them (`q` in `SrcB`, `S` in `SrcA`), within the group adder's derived bound (half a
/// quantum a term and an ulp of `Dst` an add, `matrix_unit::dot`). The worst output's share of its
/// bound.
fn outputs_within_bound(case: Case, s: &[f32], x: &Token, card: &[f32]) -> f64 {
    let Case { vh, kh, kd, vd } = case;
    let mut worst = 0f64;
    for h in 0..vh {
        let q = &x.q[h / (vh / kh) * kd..][..kd];
        let state = &s[h * kd * vd..][..kd * vd];
        for c in 0..vd {
            let b: Vec<f32> = (0..kd).map(|r| state[r * vd + c]).collect();
            let exact: f64 = q
                .iter()
                .zip(&b)
                .map(|(&a, &b)| cut(a, 10) * cut(b, 9))
                .sum();
            let bound = dot(q, &b, MEASURED).1;
            let err = (f64::from(card[h * vd + c]) - exact).abs();
            assert!(
                err <= bound,
                "{case:?} head {h} column {c}: {} is {err:e} from the exact {exact} (bound {bound:e})",
                card[h * vd + c]
            );
            worst = worst.max(err / bound);
        }
    }
    worst
}

#[test]
fn the_op_is_within_an_exact_model_and_the_composition_bit_for_bit() {
    with_device(config(), |d| {
        for (i, &case) in CASES.iter().enumerate() {
            let xs = tokens(case, 11 + i as u64, 3);
            // The exact model's case: no subnormals (the group adder's model leaves them out).
            let init = state(case, 5 + i as u64, false);
            let one = eager::<TtBackend>(case, &d, &init, &xs, true, false);
            let mut s = init.clone();
            for (t, x) in xs.iter().enumerate() {
                let next = exact_state(case, &s, x);
                assert_eq!(one.states[t], bits(&next), "{case:?} token {t}: the state");
                // `o = q S` within the group adder's bound of the exact dot of its TF32 operands,
                // `S` the state the card wrote.
                let card: Vec<f32> = one.outs[t].iter().map(|&b| f32::from_bits(b)).collect();
                let worst = outputs_within_bound(case, &next, x, &card);
                eprintln!("{case:?} token {t}: the state exact, the outputs within {worst:.3} of their bound");
                s = next;
            }
            // The composition, with signed zeros and subnormals in the state too.
            for specials in [false, true] {
                let init = state(case, 5 + i as u64, specials);
                let one = eager::<TtBackend>(case, &d, &init, &xs, true, false);
                let composed = eager::<TtBackend>(case, &d, &init, &xs, false, false);
                assert_eq!(one, composed, "{case:?} (specials {specials})");
                // The negative control: one ulp of one head's decay.
                let nudged = eager::<TtBackend>(case, &d, &init, &xs, true, true);
                let head = case.kd * case.vd;
                assert_ne!(
                    nudged.states[0][..head],
                    composed.states[0][..head],
                    "{case:?}: head 0's decay one ulp off left its state alone"
                );
                assert_eq!(
                    nudged.states[0][head..],
                    composed.states[0][head..],
                    "{case:?}: head 0's decay reached another head"
                );
            }
            eprintln!(
                "{case:?}: the state exact, the outputs bounded, the composition bit for bit"
            );
        }
    });
}

#[test]
fn on_fusion_the_op_is_tt_backend_s_bit_for_bit() {
    with_device(config(), |d| {
        for (i, &case) in CASES.iter().enumerate() {
            let xs = tokens(case, 31 + i as u64, 3);
            let init = state(case, 17 + i as u64, true);
            let fused = eager::<Tt>(case, &d, &init, &xs, true, false);
            let plain = eager::<TtBackend>(case, &d, &init, &xs, true, false);
            let composed = eager::<Tt>(case, &d, &init, &xs, false, false);
            assert_eq!(fused, plain, "{case:?}: Tt against TtBackend");
            assert_eq!(
                fused, composed,
                "{case:?}: Tt's op against Tt's composition"
            );
        }
    });
}

fn native<B: TracedBackend, const D: usize>(t: Tensor<B, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => B::float_native(t),
        TensorPrimitive::QFloat(_) => unreachable!("a float"),
    }
}

/// The step captured once over a set whose state is the rule's (written in place where the one
/// op is on), the state then set to `init` and the trace replayed over `xs`. Each replay's
/// output and state, and the trace's ops.
fn traced<B: TracedBackend>(
    case: Case,
    d: &burn_tt::TtDevice,
    init: &[f32],
    xs: &[Token],
    one: bool,
) -> (Run, Vec<OpRecord>) {
    let Case { vh, kh, kd, vd } = case;
    burn_tt::set_delta_rule_one_op(one);
    let shape = [1, vh, kd, vd];
    let zeros = vec![0f32; vh * kd * vd];
    let state = upload::<B, 4>(&zeros, shape, d);
    let st = native(state.clone());
    st.ensure_resident();
    // The token's operands as one input row: `q`, `k`, `v`, `decay`, `beta`.
    let width = 2 * kh * kd + vh * vd + 2 * vh;
    let row = |x: &Token| -> Vec<f32> { [&x.q[..], &x.k, &x.v, &x.decay, &x.beta].concat() };
    let input = upload::<B, 2>(&row(&xs[0]), [1, width], d);
    let ip = native(input.clone());
    ip.ensure_resident();
    let mut set = SharedStateTraces::<usize>::new(vec![st]).unwrap();
    set.capture(0, &[&ip], || {
        let mut s = state.clone();
        let part = |from: usize, n: usize| input.clone().slice([0..1, from..from + n]);
        let q = part(0, kh * kd).reshape([1, 1, kh, kd]);
        let k = part(kh * kd, kh * kd).reshape([1, 1, kh, kd]);
        let v = part(2 * kh * kd, vh * vd).reshape([1, 1, vh, vd]);
        let decay = part(2 * kh * kd + vh * vd, vh).reshape([1, 1, vh]);
        let beta = part(2 * kh * kd + vh * vd + vh, vh).reshape([1, 1, vh]);
        let out = match burn_tt::delta_rule(&s, &q, &k, &v, &decay, &beta) {
            Some((out, next)) => {
                s = next;
                out
            }
            None => delta_rule_composed(&mut s, q, k, v, decay, beta),
        };
        (vec![native(out)], vec![native(s)])
    })
    .unwrap();
    let init = native(upload::<B, 4>(init, shape, d));
    init.ensure_resident();
    set.write_state(&[init]).unwrap();
    let mut run = Run::default();
    for x in xs {
        let out = set
            .get(0)
            .unwrap()
            .run(vec![InputPayload::F32(row(x))])
            .unwrap();
        run.outs.push(match &out[0] {
            burn_tt::OutputPayload::F32(v) => bits(v),
            burn_tt::OutputPayload::Bits(b) => b.clone(),
        });
        let s = set.state()[0].download_device().to_vec::<f32>().unwrap();
        run.states.push(bits(&s));
    }
    let ops = set.get(0).unwrap().ops().unwrap();
    burn_tt::set_delta_rule_one_op(true);
    (run, ops)
}

/// How many of the ops' lists `f` picks (an op of joined lists is named `a + b`).
fn count(ops: &[OpRecord], f: impl Fn(&str) -> bool) -> usize {
    ops.iter()
        .flat_map(|o| o.what.split(" + "))
        .filter(|w| f(w))
        .count()
}

#[test]
fn traced_the_op_writes_its_state_in_place_bit_for_bit() {
    with_device(config(), |d| {
        for (i, &case) in CASES.iter().enumerate() {
            let xs = tokens(case, 51 + i as u64, 3);
            let init = state(case, 23 + i as u64, true);
            let (one, one_ops) = traced::<TtBackend>(case, &d, &init, &xs, true);
            let (_, composed_ops) = traced::<TtBackend>(case, &d, &init, &xs, false);
            let eager_one = eager::<TtBackend>(case, &d, &init, &xs, true, false);
            assert_eq!(
                one, eager_one,
                "{case:?}: the replays against the eager op's steps"
            );
            // The state against the exact model, token after token (no subnormals: its case).
            let clean = state(case, 23 + i as u64, false);
            let (run, _) = traced::<TtBackend>(case, &d, &clean, &xs, true);
            let mut s = clean.clone();
            for (t, x) in xs.iter().enumerate() {
                s = exact_state(case, &s, x);
                assert_eq!(
                    run.states[t],
                    bits(&s),
                    "{case:?} token {t}: the replayed state"
                );
            }
            assert_eq!(
                count(&one_ops, |w| w == "delta rule gather"),
                1,
                "{case:?}: one op a step"
            );
            assert_eq!(
                count(&one_ops, |w| w.starts_with("copy_into")),
                0,
                "{case:?}: the state written in place needs no write-back"
            );
            eprintln!(
                "MEASURE {case:?}: {} ops a step against the composition's {}",
                one_ops.len(),
                composed_ops.len()
            );
        }
    });
}

/// Found 2026-12-15 by this gate (fixed in `Session::zero_row`): a constant the session kept for
/// every op after (a ragged row gather's zero row, C2'; a short softmax's mask, C2r) was made in a
/// capture that cannot pause (one applying a plan), so one of that trace's ops wrote it and its
/// memory went with the trace, while the session still handed it out. After the one op's and the
/// composition's traces of two shapes were captured and dropped, the eager composition of
/// `[32, 96]` states (6 value heads of 2 key heads) computed a wrong `k^T d` (2,123 of 18,432
/// state values; outer products up to 8,304 against at most 0.5): its row gathers' padding, claimed
/// zero, was not. Such constants now serve their capture alone.
#[test]
fn the_composition_is_right_after_dropped_traces() {
    with_device(config(), |d| {
        for (i, &c) in CASES[1..].iter().enumerate() {
            let xs = tokens(c, 52 + i as u64, 3);
            let init = state(c, 24 + i as u64, true);
            let _ = traced::<TtBackend>(c, &d, &init, &xs, true);
            let _ = traced::<TtBackend>(c, &d, &init, &xs, false);
        }
        let case = CASES[2];
        let xs = tokens(case, 53, 3);
        let init = state(case, 25, true);
        let model = bits(&exact_state(case, &init, &xs[0]));
        let e = eager::<TtBackend>(case, &d, &init, &xs, false, false);
        let wrong = e.states[0]
            .iter()
            .zip(&model)
            .filter(|(x, y)| x != y)
            .count();
        assert_eq!(
            wrong, 0,
            "the eager composition's state: {wrong} values off the exact model"
        );
    });
}
