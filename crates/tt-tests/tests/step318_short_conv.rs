//! The short convolution as one op with its state in place (Inkling 2 Mini,
//! `tt_models::inkling`): a decode step's causal depthwise convolution reads its window `[state, x]`
//! (`tt_models::short_conv::window`), takes its taps over it, and leaves the window's last
//! `kernel - 1` rows as the next state (`tt_models::short_conv::advance`). Inside a traced step
//! that owns the state, the advance is one op writing those rows over the state's own buffer
//! (`burn_tt::conv_state_shift`, `Session::write_row_runs`); composed (gates only,
//! `burn_tt::set_conv_one_op(false)`), the state is the window's row view, which the trace
//! repacks and copies back after every replay (Inkling: 96 entries, ~2 ms a step on one card,
//! profile `1796827025`).
//!
//! The claims, through the models' own convolutions (`short_conv::residual`, Inkling's;
//! `short_conv::silu`, Gated DeltaNet's in Qwen3.5 and Qwen4) and a plain window sum, over the
//! kernel sizes and channel counts the models use (kernel 4; Inkling's 1,024 and 2,304 channels,
//! Gated DeltaNet's 8,192 in Qwen3.5-4B) and others (kernels 2 and 5, ragged 40 and 80
//! channels), one row a step and a prompt chunk's five:
//! - **Bit for bit burn-flex:** every replay's state, from an empty (zero) state, is burn-flex's
//!   after the same steps, and the plain window sum's output too (its data dyadic, so every
//!   product and sum is exact in any order). The state also with signed zeros, infinities, NaNs
//!   with payloads and subnormals, against the host's shift of the bits.
//! - **Bit for bit the composition:** the one op's replays (state carried across them, residency
//!   planned) give the composed trace's outputs and states, and the eager steps' on the card, for
//!   every convolution, on `TtBackend` and on `Tt` (burn-fusion, the shift a custom op in its
//!   stream).
//! - **One op, no write-back:** the one op's trace holds one row run write a state and no
//!   `copy_into`; the composed trace copies each state back. A toy Inkling block (four
//!   convolutions, as a layer visit) and a toy Gated DeltaNet block take fewer runs between kept
//!   barriers (`MEASURE` lines). A batch of two sequences' states, and two cards' replicated state
//!   (`burn_tt::tp::TpEngine`, each card shifting its copy).
//!
//! **Negative controls:** a step that shifts its state by one row too few, through the same op,
//! and one that skips the write, each leave a state (and later outputs) that differ from
//! burn-flex's, so equal bits above say each state was shifted by its step's rows.

use burn::tensor::{backend::Backend, DType, Tensor, TensorData, TensorPrimitive};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{
    InputPayload, OutputPayload, SharedStateTraces, TileChoice, Tt, TtBackend, TtDevice, TtTensor,
};
use tt_kernels::trace::OpRecord;
use tt_models::generate::TracedBackend;
use tt_models::short_conv;
use tt_tests::burn_device::{with_device, Config};

fn config() -> Config {
    config_on(8)
}

fn config_on(tiles: usize) -> Config {
    Config {
        tiles: Some(TileChoice::Count(tiles)),
        budget: 1 << 40,
        ..Config::default()
    }
}

/// Which convolution a step runs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// The window times the taps, summed (exact on dyadic data: the oracle's case).
    Plain,
    /// Inkling's: `(conv(x) + x) / sqrt(kernel + 1)`.
    Residual,
    /// Gated DeltaNet's: `silu(conv(x))`.
    Silu,
}

/// What a step does with its state.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Probe {
    /// The model's convolution, its state advanced by its rows.
    Model,
    /// The window sum, the state shifted by one row too few (the same op, `from = t - 1`).
    Short,
    /// The window sum, the state's write skipped (the step returns the state it read).
    Skip,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    kind: Kind,
    kernel: usize,
    c: usize,
    t: usize,
    /// Sequences a step (a batch's).
    n: usize,
}

impl Case {
    fn past(self) -> usize {
        self.kernel - 1
    }
    fn state_shape(self) -> [usize; 3] {
        [self.n, self.past(), self.c]
    }
    fn x_shape(self) -> [usize; 3] {
        [self.n, self.t, self.c]
    }
    fn state_len(self) -> usize {
        self.n * self.past() * self.c
    }
    fn x_len(self) -> usize {
        self.n * self.t * self.c
    }
}

const CASES: [Case; 8] = [
    Case {
        kind: Kind::Plain,
        kernel: 4,
        c: 1024,
        t: 1,
        n: 1,
    },
    Case {
        kind: Kind::Plain,
        kernel: 4,
        c: 40,
        t: 5,
        n: 1,
    },
    Case {
        kind: Kind::Plain,
        kernel: 2,
        c: 80,
        t: 1,
        n: 1,
    },
    Case {
        kind: Kind::Plain,
        kernel: 5,
        c: 96,
        t: 1,
        n: 1,
    },
    Case {
        kind: Kind::Residual,
        kernel: 4,
        c: 2304,
        t: 1,
        n: 1,
    },
    Case {
        kind: Kind::Residual,
        kernel: 4,
        c: 40,
        t: 1,
        n: 1,
    },
    Case {
        kind: Kind::Silu,
        kernel: 4,
        c: 8192,
        t: 1,
        n: 1,
    },
    // A batch of two sequences' states, `[2, 3, 72]`.
    Case {
        kind: Kind::Plain,
        kernel: 4,
        c: 72,
        t: 1,
        n: 2,
    },
];

/// One step of `kind` over `x` (`[1, t, c]`), `state` advanced as `probe` says.
fn step<B: Backend>(
    kind: Kind,
    probe: Probe,
    x: Tensor<B, 3>,
    state: &mut Tensor<B, 3>,
    taps: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let [_, t, _] = x.dims();
    let kernel = taps.dims()[1];
    match (kind, probe) {
        (Kind::Residual, Probe::Model) => {
            short_conv::residual(x, state, taps, None, ((kernel + 1) as f64).sqrt(), None)
        }
        (Kind::Silu, Probe::Model) => {
            short_conv::silu(x, state, taps, &short_conv::After::Advanced)
        }
        _ => {
            let w = short_conv::window(state, x);
            let y = if t == 1 {
                (w.clone() * taps).sum_dim(1)
            } else {
                let mut y = w.clone().narrow(1, 0, t) * taps.clone().narrow(1, 0, 1);
                for j in 1..kernel {
                    y = y + w.clone().narrow(1, j, t) * taps.clone().narrow(1, j, 1);
                }
                y
            };
            match probe {
                Probe::Model => short_conv::advance(state, &w, t),
                Probe::Short => {
                    *state = burn_tt::conv_state_shift(state, &w, t - 1)
                        .unwrap_or_else(|| w.clone().narrow(1, t - 1, kernel - 1));
                }
                Probe::Skip => {}
            }
            y
        }
    }
}

/// `n` dyadic datums, multiples of `1 / scale` in `(-range, range)`: every product and sum of a
/// step is exact in F32, so any order of them gives the same bits.
fn dyadic(seed: u64, n: usize, range: i64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x % (2 * range as u64)) as i64 - range) as f32 / scale
        })
        .collect()
}

/// `n` datums' bits with the edge cases among them: signed zeros, infinities, NaNs with
/// payloads, subnormals and the extremes, between normal values of both signs.
fn specials(seed: u64, n: usize) -> Vec<u32> {
    const EDGE: [u32; 10] = [
        0x0000_0000,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_1234,
        0xffa0_0001,
        0x0000_0001,
        0x807f_ffff,
        0x7f7f_ffff,
        0x0080_0000,
    ];
    let mut x = seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if i % 7 == 3 {
                EDGE[(x % EDGE.len() as u64) as usize]
            } else {
                ((x >> 32) as u32 & 0x8000_0000)
                    | (100 + (x >> 8) as u32 % 50) << 23
                    | x as u32 & 0x7f_ffff
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn floats(b: &[u32]) -> Vec<f32> {
    b.iter().map(|&b| f32::from_bits(b)).collect()
}

fn upload<B: Backend, const D: usize>(v: &[u32], shape: [usize; D], d: &B::Device) -> Tensor<B, D> {
    Tensor::<B, D>::from_data(TensorData::new(floats(v), shape), (d, DType::F32))
}

fn native<B: TracedBackend, const D: usize>(t: Tensor<B, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => B::float_native(t),
        TensorPrimitive::QFloat(_) => unreachable!("a float"),
    }
}

/// A tensor's bits as the card holds them (its buffer, not a host copy).
fn device_bits(t: &TtTensor) -> Vec<u32> {
    bits(&t.download_device().to_vec::<f32>().unwrap())
}

/// What a run of steps left: each step's output and state, and (traced) the trace's ops and
/// captures begun.
#[derive(Debug, Default)]
struct Run {
    ys: Vec<Vec<u32>>,
    states: Vec<Vec<u32>>,
    ops: Vec<OpRecord>,
    captures: u64,
}

/// The steps over `xs` (each `[t, c]`) from `init`, on the host or eagerly on a device.
fn eager<B: Backend>(
    case: Case,
    d: &B::Device,
    taps: &[u32],
    init: &[u32],
    xs: &[Vec<u32>],
) -> Run {
    let taps = upload::<B, 3>(taps, [1, case.kernel, case.c], d);
    let mut state = upload::<B, 3>(init, case.state_shape(), d);
    let mut run = Run::default();
    for x in xs {
        let x = upload::<B, 3>(x, case.x_shape(), d);
        let y = step(case.kind, Probe::Model, x, &mut state, taps.clone());
        run.ys.push(bits(&y.into_data().to_vec::<f32>().unwrap()));
        run.states
            .push(bits(&state.clone().into_data().to_vec::<f32>().unwrap()));
    }
    run
}

/// The step captured once over a set whose state is the convolution's (written in place where
/// the one op is on), the state then set to `init` and the trace replayed over `xs`.
fn traced<B: TracedBackend>(
    case: Case,
    probe: Probe,
    d: &TtDevice,
    taps: &[u32],
    init: &[u32],
    xs: &[Vec<u32>],
    scope: u64,
) -> Run {
    let taps = upload::<B, 3>(taps, [1, case.kernel, case.c], d);
    native(taps.clone()).ensure_resident();
    let zeros = vec![0u32; case.state_len()];
    let state = upload::<B, 3>(&zeros, case.state_shape(), d);
    let st = native(state.clone());
    st.ensure_resident();
    let x = upload::<B, 2>(&xs[0], [case.n * case.t, case.c], d);
    let xp = native(x.clone());
    xp.ensure_resident();
    let mut set = SharedStateTraces::<usize>::new(vec![st]).unwrap();
    set.set_plan_scope(scope);
    let captures = burn_tt::probe_captures(*d).unwrap();
    set.capture(0, &[&xp], || {
        let mut s = state.clone();
        let y = step(
            case.kind,
            probe,
            x.clone().reshape(case.x_shape()),
            &mut s,
            taps.clone(),
        );
        (vec![native(y)], vec![native(s)])
    })
    .unwrap();
    let captures = burn_tt::probe_captures(*d).unwrap() - captures;
    // The capture's own runs advanced the state: it starts from `init`.
    let init = native(upload::<B, 3>(init, case.state_shape(), d));
    init.ensure_resident();
    set.write_state(&[init]).unwrap();
    let mut run = Run {
        captures,
        ..Run::default()
    };
    for x in xs {
        let out = set
            .get(0)
            .unwrap()
            .run(vec![InputPayload::Bits(x.clone())])
            .unwrap();
        run.ys.push(match &out[0] {
            OutputPayload::F32(v) => bits(v),
            OutputPayload::Bits(b) => b.clone(),
        });
        run.states.push(device_bits(&set.state()[0]));
    }
    run.ops = set.get(0).unwrap().ops().unwrap();
    run
}

/// How many of the ops' lists `f` picks (an op of joined lists is named `a + b`).
fn count(ops: &[OpRecord], f: impl Fn(&str) -> bool) -> usize {
    ops.iter()
        .flat_map(|o| o.what.split(" + "))
        .filter(|w| f(w))
        .count()
}

fn shifts(ops: &[OpRecord]) -> usize {
    count(ops, |w| w == "row run write list")
}

fn copies(ops: &[OpRecord]) -> usize {
    count(ops, |w| w.starts_with("copy_into"))
}

/// A case, its taps, its steps' `x`s and burn-flex's run of them.
type Plan = (Case, Vec<u32>, Vec<Vec<u32>>, Run);

/// The host's shift of one sequence's state bits past a step's `x` (`[t, c]`): `[state, x]`'s
/// last rows.
fn host_shift(case: Case, state: &[u32], x: &[u32]) -> Vec<u32> {
    let window: Vec<u32> = state.iter().chain(x).copied().collect();
    window[case.t * case.c..].to_vec()
}

#[test]
fn the_state_shifted_in_place_is_flex_s_and_the_composition_s_bit_for_bit() {
    // Each case's data and burn-flex's steps, made on the host while no fork is open.
    let plans: Vec<Plan> = tt_ttsim::outside_fork(|| {
        CASES
            .iter()
            .enumerate()
            .map(|(i, &case)| {
                let taps = bits(&dyadic(11 + i as u64, case.kernel * case.c, 8, 4.0));
                let xs: Vec<Vec<u32>> = (0..5)
                    .map(|k| bits(&dyadic(100 * i as u64 + k, case.x_len(), 32, 8.0)))
                    .collect();
                let zeros = vec![0u32; case.state_len()];
                let flex = eager::<Flex>(case, &FlexDevice, &taps, &zeros, &xs);
                (case, taps, xs, flex)
            })
            .collect()
    });
    with_device(config(), |d| {
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        for (i, (case, taps, xs, flex)) in plans.iter().enumerate() {
            let case = *case;
            let zeros = vec![0u32; case.state_len()];
            let scope =
                |on: bool, probe: u64| 318 << 16 | (i as u64) << 8 | probe << 1 | u64::from(on);
            burn_tt::set_conv_one_op(true);
            let on = traced::<TtBackend>(case, Probe::Model, &d, taps, &zeros, xs, scope(true, 0));
            burn_tt::set_conv_one_op(false);
            let off =
                traced::<TtBackend>(case, Probe::Model, &d, taps, &zeros, xs, scope(false, 0));
            burn_tt::set_conv_one_op(true);
            let card = eager::<TtBackend>(case, &d, taps, &zeros, xs);
            for k in 0..xs.len() {
                let what = format!("{case:?}, step {k}");
                assert_eq!(
                    on.states[k], flex.states[k],
                    "{what}: the state against burn-flex"
                );
                assert_eq!(
                    on.states[k], off.states[k],
                    "{what}: the state against the composition"
                );
                assert_eq!(
                    on.states[k], card.states[k],
                    "{what}: the state against the eager step"
                );
                assert_eq!(
                    on.ys[k], off.ys[k],
                    "{what}: the output against the composition"
                );
                assert_eq!(
                    on.ys[k], card.ys[k],
                    "{what}: the output against the eager step"
                );
                // The window sum's output too; Inkling's division and Gated DeltaNet's SiLU are
                // the models' own arithmetic, unchanged here (the composition's bits above), and
                // not IEEE-exact against burn-flex.
                if case.kind == Kind::Plain {
                    assert_eq!(on.ys[k], flex.ys[k], "{what}: the output against burn-flex");
                }
            }
            assert!(flex.states[0].iter().any(|&w| w != 0), "{case:?}: a state");
            // The one op's capture planned for residency and its plan taken (its plan pass and
            // itself); the composition's too where it had anything to plan, never refused.
            assert_eq!(
                on.captures, 2,
                "{case:?}: the one op's capture residency planned"
            );
            assert!(
                off.captures <= 2,
                "{case:?}: the composition's planned capture refused"
            );
            assert_eq!(shifts(&on.ops), 1, "{case:?}: one row run write");
            assert_eq!(copies(&on.ops), 0, "{case:?}: no write-back");
            assert_eq!(shifts(&off.ops), 0, "{case:?}: the composition's ops");
            assert!(
                copies(&off.ops) >= 1,
                "{case:?}: the composition writes back"
            );
            println!(
                "MEASURE short conv: {case:?}: {} steps bit for bit; one op {} runs, composed {} runs",
                xs.len(),
                on.ops.len(),
                off.ops.len()
            );

            // The negative controls, from the same empty state: one row too few, and no write.
            if case.kind == Kind::Plain {
                for probe in [Probe::Short, Probe::Skip] {
                    let bad = traced::<TtBackend>(
                        case,
                        probe,
                        &d,
                        taps,
                        &zeros,
                        xs,
                        scope(true, probe as u64),
                    );
                    assert_ne!(
                        bad.states[0], flex.states[0],
                        "{case:?} {probe:?}: the state"
                    );
                    assert_ne!(bad.ys[1], flex.ys[1], "{case:?} {probe:?}: the next output");
                }
            }
        }
    });
}

/// Every datum moves bit for bit: a state of signed zeros, infinities, NaNs with payloads and
/// subnormals, shifted past steps of such rows, is the host's shift of the bits.
#[test]
fn the_shift_moves_every_datum_bit_for_bit() {
    let case = Case {
        kind: Kind::Plain,
        kernel: 4,
        c: 80,
        t: 1,
        n: 1,
    };
    let taps = bits(&dyadic(5, case.kernel * case.c, 8, 4.0));
    let init = specials(1, case.state_len());
    let xs: Vec<Vec<u32>> = (0..4).map(|k| specials(10 + k, case.x_len())).collect();
    let mut want = Vec::new();
    let mut s = init.clone();
    for x in &xs {
        s = host_shift(case, &s, x);
        want.push(s.clone());
    }
    with_device(config(), |d| {
        burn_tt::set_conv_one_op(true);
        let on = traced::<TtBackend>(case, Probe::Model, &d, &taps, &init, &xs, 318 << 16 | 0xf0);
        burn_tt::set_conv_one_op(false);
        let off = traced::<TtBackend>(case, Probe::Model, &d, &taps, &init, &xs, 318 << 16 | 0xf1);
        burn_tt::set_conv_one_op(true);
        assert_eq!(shifts(&on.ops), 1, "one row run write");
        assert_eq!(copies(&on.ops), 0, "no write-back");
        for k in 0..xs.len() {
            assert_eq!(on.states[k], want[k], "step {k}: the host's shift");
            assert_eq!(on.ys[k], off.ys[k], "step {k}: the composition's output");
        }
    });
}

/// On `Tt` (burn-fusion over `TtBackend`), the shift a custom op queued after the window's
/// readers: the same bits as `TtBackend`'s, and no write-back.
#[test]
fn on_fusion_the_shift_is_tt_backend_s_bit_for_bit() {
    let cases = [CASES[4], CASES[6]];
    with_device(config(), |d| {
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        for (i, case) in cases.into_iter().enumerate() {
            let taps = bits(&dyadic(21 + i as u64, case.kernel * case.c, 8, 4.0));
            let init = bits(&dyadic(31 + i as u64, case.state_len(), 32, 8.0));
            let xs: Vec<Vec<u32>> = (0..4)
                .map(|k| bits(&dyadic(41 + k, case.x_len(), 32, 8.0)))
                .collect();
            let scope = |b: u64| 318 << 16 | 0x100 | (i as u64) << 4 | b;
            let fused = traced::<Tt>(case, Probe::Model, &d, &taps, &init, &xs, scope(1));
            let plain = traced::<TtBackend>(case, Probe::Model, &d, &taps, &init, &xs, scope(2));
            burn_tt::set_conv_one_op(false);
            let composed = traced::<Tt>(case, Probe::Model, &d, &taps, &init, &xs, scope(3));
            burn_tt::set_conv_one_op(true);
            assert_eq!(fused.ys, plain.ys, "{case:?}: outputs");
            assert_eq!(fused.states, plain.states, "{case:?}: states");
            assert_eq!(
                fused.ys, composed.ys,
                "{case:?}: outputs against the composition"
            );
            assert_eq!(
                fused.states, composed.states,
                "{case:?}: states against the composition"
            );
            assert_eq!(shifts(&fused.ops), 1, "{case:?}: {:?}", fused.ops);
            assert_eq!(copies(&fused.ops), 0, "{case:?}");
            println!(
                "MEASURE short conv: Tt {case:?}: one op {} runs, composed {} runs",
                fused.ops.len(),
                composed.ops.len()
            );
        }
    });
}

/// A toy block's weights, `[in, out]` products' and taps, dyadic.
struct Toy {
    hidden: usize,
    widths: Vec<usize>,
    shapes: Vec<[usize; 2]>,
    products: Vec<Vec<u32>>,
    taps: Vec<Vec<u32>>,
}

/// Which block.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Block {
    /// An Inkling layer visit's four convolutions: key and value (`kv` wide) after their
    /// products from the input, attention (`hidden` wide) after their sum's product, MLP after
    /// the attention's output's.
    Inkling,
    /// A Gated DeltaNet's: the `qkv` product, its convolution and SiLU, the queries times the
    /// keys, the output product.
    DeltaNet,
}

const KERNEL: usize = 4;

fn toy(block: Block) -> Toy {
    let (hidden, widths, shapes): (usize, Vec<usize>, Vec<[usize; 2]>) = match block {
        // Half Inkling's widths: kv 512, hidden 1152.
        Block::Inkling => (
            1152,
            vec![512, 512, 1152, 1152],
            vec![[1152, 512], [1152, 512], [512, 1152], [1152, 1152]],
        ),
        // Queries and keys 512 wide, values 512: a conv of 1,536 channels.
        Block::DeltaNet => (256, vec![1536], vec![[256, 1536], [512, 256]]),
    };
    Toy {
        hidden,
        shapes: shapes.clone(),
        products: shapes
            .iter()
            .enumerate()
            .map(|(i, s)| bits(&dyadic(60 + i as u64, s[0] * s[1], 8, 64.0)))
            .collect(),
        taps: widths
            .iter()
            .enumerate()
            .map(|(i, &w)| bits(&dyadic(70 + i as u64, KERNEL * w, 8, 4.0)))
            .collect(),
        widths,
    }
}

/// The block's step over `x` (`[1, 1, hidden]`), its states advanced.
fn block_step<B: Backend>(
    block: Block,
    x: Tensor<B, 3>,
    states: &mut [Tensor<B, 3>],
    products: &[Tensor<B, 2>],
    taps: &[Tensor<B, 3>],
) -> Tensor<B, 3> {
    let scale = ((KERNEL + 1) as f64).sqrt();
    let p = |t: Tensor<B, 3>, w: &Tensor<B, 2>| t.matmul(w.clone().unsqueeze::<3>());
    match block {
        Block::Inkling => {
            let [sk, sv, sa, sm] = states else {
                unreachable!("four states")
            };
            let k = short_conv::residual(
                p(x.clone(), &products[0]),
                sk,
                taps[0].clone(),
                None,
                scale,
                None,
            );
            let v =
                short_conv::residual(p(x, &products[1]), sv, taps[1].clone(), None, scale, None);
            let a = short_conv::residual(
                p(k * v, &products[2]),
                sa,
                taps[2].clone(),
                None,
                scale,
                None,
            );
            short_conv::residual(p(a, &products[3]), sm, taps[3].clone(), None, scale, None)
        }
        Block::DeltaNet => {
            let mixed = short_conv::silu(
                p(x, &products[0]),
                &mut states[0],
                taps[0].clone(),
                &short_conv::After::Advanced,
            );
            let q = mixed.clone().narrow(2, 0, 512);
            let k = mixed.narrow(2, 512, 512);
            p(q * k, &products[1])
        }
    }
}

/// The block captured over a set whose state is its convolutions', replayed over `xs`; and the
/// same steps eagerly.
fn block_runs<B: TracedBackend>(
    block: Block,
    d: &TtDevice,
    toy: &Toy,
    init: &[Vec<u32>],
    xs: &[Vec<u32>],
    scope: u64,
) -> (Run, Run) {
    let products: Vec<Tensor<B, 2>> = toy
        .products
        .iter()
        .zip(&toy.shapes)
        .map(|(w, &s)| upload::<B, 2>(w, s, d))
        .collect();
    let taps: Vec<Tensor<B, 3>> = toy
        .taps
        .iter()
        .zip(&toy.widths)
        .map(|(t, &w)| upload::<B, 3>(t, [1, KERNEL, w], d))
        .collect();
    for t in products
        .iter()
        .map(|t| native(t.clone()))
        .chain(taps.iter().map(|t| native(t.clone())))
    {
        t.ensure_resident();
    }
    let state_of = |bits: &[u32], w: usize| upload::<B, 3>(bits, [1, KERNEL - 1, w], d);
    // Eagerly, from `init`.
    let mut eager = Run::default();
    let mut states: Vec<Tensor<B, 3>> = init
        .iter()
        .zip(&toy.widths)
        .map(|(b, &w)| state_of(b, w))
        .collect();
    for x in xs {
        let x = upload::<B, 3>(x, [1, 1, toy.hidden], d);
        let y = block_step(block, x, &mut states, &products, &taps);
        eager.ys.push(bits(&y.into_data().to_vec::<f32>().unwrap()));
        eager.states.push(
            states
                .iter()
                .flat_map(|s| bits(&s.clone().into_data().to_vec::<f32>().unwrap()))
                .collect(),
        );
    }
    // Traced.
    let zeros: Vec<Tensor<B, 3>> = toy
        .widths
        .iter()
        .map(|&w| state_of(&vec![0; (KERNEL - 1) * w], w))
        .collect();
    let st: Vec<TtTensor> = zeros.iter().map(|z| native(z.clone())).collect();
    for s in &st {
        s.ensure_resident();
    }
    let x = upload::<B, 2>(&xs[0], [1, toy.hidden], d);
    let xp = native(x.clone());
    xp.ensure_resident();
    let mut set = SharedStateTraces::<usize>::new(st).unwrap();
    set.set_plan_scope(scope);
    let captures = burn_tt::probe_captures(*d).unwrap();
    set.capture(0, &[&xp], || {
        let mut s = zeros.clone();
        let y = block_step(
            block,
            x.clone().reshape([1, 1, toy.hidden]),
            &mut s,
            &products,
            &taps,
        );
        (vec![native(y)], s.into_iter().map(native).collect())
    })
    .unwrap();
    let mut traced = Run {
        captures: burn_tt::probe_captures(*d).unwrap() - captures,
        ..Run::default()
    };
    let init: Vec<TtTensor> = init
        .iter()
        .zip(&toy.widths)
        .map(|(b, &w)| native(state_of(b, w)))
        .collect();
    for t in &init {
        t.ensure_resident();
    }
    set.write_state(&init).unwrap();
    for x in xs {
        let out = set
            .get(0)
            .unwrap()
            .run(vec![InputPayload::Bits(x.clone())])
            .unwrap();
        traced.ys.push(match &out[0] {
            OutputPayload::F32(v) => bits(v),
            OutputPayload::Bits(b) => b.clone(),
        });
        traced
            .states
            .push(set.state().iter().flat_map(device_bits).collect());
    }
    traced.ops = set.get(0).unwrap().ops().unwrap();
    (traced, eager)
}

/// A toy Inkling block and a toy Gated DeltaNet block, each traced with its states in place, are
/// the composed block bit for bit (and their eager steps), with fewer runs between kept barriers.
#[test]
fn toy_blocks_take_fewer_runs_bit_for_bit() {
    with_device(config_on(32), |d| {
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        for (b, block) in [Block::Inkling, Block::DeltaNet].into_iter().enumerate() {
            let toy = toy(block);
            let init: Vec<Vec<u32>> = toy
                .widths
                .iter()
                .enumerate()
                .map(|(i, &w)| bits(&dyadic(80 + i as u64, (KERNEL - 1) * w, 32, 8.0)))
                .collect();
            let xs: Vec<Vec<u32>> = (0..4)
                .map(|k| bits(&dyadic(90 + k, toy.hidden, 32, 8.0)))
                .collect();
            for fused in [false, true] {
                let scope = |on: bool| {
                    318 << 16 | 0x200 | (b as u64) << 4 | u64::from(fused) << 1 | u64::from(on)
                };
                let run = |on: bool| {
                    burn_tt::set_conv_one_op(on);
                    let r = if fused {
                        block_runs::<Tt>(block, &d, &toy, &init, &xs, scope(on))
                    } else {
                        block_runs::<TtBackend>(block, &d, &toy, &init, &xs, scope(on))
                    };
                    burn_tt::set_conv_one_op(true);
                    r
                };
                let (on, eager) = run(true);
                let (off, _) = run(false);
                let what = format!("{block:?}, {}", if fused { "Tt" } else { "TtBackend" });
                assert_eq!(on.ys, off.ys, "{what}: outputs against the composition");
                assert_eq!(
                    on.states, off.states,
                    "{what}: states against the composition"
                );
                assert_eq!(on.ys, eager.ys, "{what}: outputs against the eager steps");
                assert_eq!(
                    on.states, eager.states,
                    "{what}: states against the eager steps"
                );
                assert_eq!(
                    [on.captures, off.captures],
                    [2, 2],
                    "{what}: residency planned"
                );
                assert_eq!(shifts(&on.ops), toy.widths.len(), "{what}: {:?}", on.ops);
                assert_eq!(copies(&on.ops), 0, "{what}");
                assert!(
                    on.ops.len() < off.ops.len(),
                    "{what}: one op {} runs, composed {}: {:?} against {:?}",
                    on.ops.len(),
                    off.ops.len(),
                    on.ops
                        .iter()
                        .map(|o| (o.what, o.entries.iter().filter(|r| !r.is_empty()).count()))
                        .collect::<Vec<_>>(),
                    off.ops
                        .iter()
                        .map(|o| (o.what, o.entries.iter().filter(|r| !r.is_empty()).count()))
                        .collect::<Vec<_>>()
                );
                println!(
                    "MEASURE short conv: toy {what} block: one op {} runs ({} shifts), composed {} runs ({} write-back lists)",
                    on.ops.len(),
                    shifts(&on.ops),
                    off.ops.len(),
                    copies(&off.ops)
                );
            }
        }
    });
}

/// `bh_x2`'s two links, card 0 at `a` (`step291`).
#[cfg(not(feature = "silicon"))]
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

/// The tensor-parallel engine over ttsim's two chips, attached as Burn device 0 (`step310`'s).
#[cfg(not(feature = "silicon"))]
fn attach_tp() -> burn_tt::AttachGuard {
    use tt_kernels::session::Session;
    use tt_ttsim::{LibTtsim, Simulator};
    burn_tt::attach(TtDevice::new(0), |serve| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path())
            .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let mut s = Session::open(
                    tt_device::Device::open(t).unwrap(),
                    tt_firmware_images::ROLES,
                    TileChoice::Count(8),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let t = |x| tt_isa::eth::Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| tt_kernels::link::Link { a: t(a), b: t(b) });
        let mesh = tt_kernels::mesh::Mesh::new(
            sessions.try_into().ok().unwrap(),
            links,
            tt_firmware_images::ETH_E1,
        )
        .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let mut engine = burn_tt::tp::TpEngine::new(
            mesh,
            tt_kernels::matmul::SrcRoute::Tf32FromFp32,
            tt_kernels::matmul::Fidelity::HiFi4,
            1 << 40,
            1024,
        )?;
        serve.serve(&mut engine);
        Ok(())
    })
    .unwrap()
}

/// On two cards (`burn_tt::tp::TpEngine`, Inkling's served configuration) a replicated state is
/// shifted on each card in place: burn-flex's states and the composition's outputs and states bit
/// for bit, and no write-back.
#[cfg(not(feature = "silicon"))]
#[test]
fn on_two_cards_each_card_shifts_its_copy_in_place() {
    let case = CASES[4];
    let taps = bits(&dyadic(51, case.kernel * case.c, 8, 4.0));
    let zeros = vec![0u32; case.state_len()];
    let xs: Vec<Vec<u32>> = (0..4)
        .map(|k| bits(&dyadic(61 + k, case.x_len(), 32, 8.0)))
        .collect();
    let flex = tt_ttsim::outside_fork(|| eager::<Flex>(case, &FlexDevice, &taps, &zeros, &xs));
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = attach_tp();
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        burn_tt::set_conv_one_op(true);
        let on = traced::<TtBackend>(
            case,
            Probe::Model,
            &d,
            &taps,
            &zeros,
            &xs,
            318 << 16 | 0x300,
        );
        burn_tt::set_conv_one_op(false);
        let off = traced::<TtBackend>(
            case,
            Probe::Model,
            &d,
            &taps,
            &zeros,
            &xs,
            318 << 16 | 0x301,
        );
        burn_tt::set_conv_one_op(true);
        assert_eq!(
            on.states, flex.states,
            "two cards: the states against burn-flex"
        );
        assert_eq!(
            on.states, off.states,
            "two cards: the states against the composition"
        );
        assert_eq!(
            on.ys, off.ys,
            "two cards: the outputs against the composition"
        );
        assert_eq!(copies(&on.ops), 0, "two cards: no write-back");
        assert!(
            copies(&off.ops) >= 1,
            "two cards: the composition writes back"
        );
        println!(
            "MEASURE short conv: two cards {case:?}: one op {} runs, composed {} runs",
            on.ops.len(),
            off.ops.len()
        );
    }) {
        panic!("{e}");
    }
}
