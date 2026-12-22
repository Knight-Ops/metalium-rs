//! The causal depthwise convolution as one op (`docs/plans/l1-dataflow` track 3B,
//! `tt_kernels::causal_conv`, `Session::causal_conv`): `y[i] = sum_j taps[j] [state, x][i + j d]`
//! in tap order, then an epilogue, the window never materialized -- each tap's shifted input laid
//! into `Dst` by unpacker 0 from whole tiles, aimed by its address counters
//! (`probe_conv_shift`).
//!
//! The claims, over every shape class the models take and the op's edges: one token (`t = 1`, a
//! decode step's, from the state alone), a tile row, several, and a prompt chunk's 1,024 rows;
//! dilation 1 (Gated DeltaNet's kernel 4) and 3 (Qwen4's n-gram layer, a state of 9 rows); 2 and
//! 3 taps, a state of the 32 rows the op takes at most; whole tiles and ragged rows and columns;
//! each epilogue (none, `silu`, Inkling's `(y + x) / scale`); runs cut across units:
//! - **Bit for bit the composition:** every output datum is what the composition's own programs
//!   compute -- `MUL` of each slice by its tap row (a row broadcast), `ADD` of the running sum and
//!   the product, then `SIGMOID` and `MUL` (Burn's `silu`) or `ADD` and `DIV_SCALAR` -- run by the
//!   SFPU interpreter (`sfpu::ops::reference`) over the host's window. Inputs carry signed zeros,
//!   subnormals, infinities, NaNs with payloads and the extremes.
//! - **Padding:** the output's is undefined, the inputs' claims untouched; a ragged output
//!   chained into a sum over columns is the oracle's sum.
//!
//! **Negative controls:** the device's output is not the oracle's with the taps in reverse order
//! (a wrong tap), at another dilation (a wrong shift), or after a zero state (a stale one); and an
//! op the card does not take (five taps, a state of the wrong length, an I32 input) is refused
//! before it runs.
use tt_kernels::{
    causal_conv::Epilogue,
    kind,
    session::{Session, TileChoice},
    sfpu::ops::{kind_sfpu, reference},
    tensor::{Elem, Pad},
};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_session(tiles: usize, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    if let Err(e) = fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(tiles),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(tiles),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// Raw FP32 patterns: the specials every few datums, distinct normals of both signs elsewhere.
fn data(seed: u64, n: usize, specials: bool) -> Vec<u32> {
    const SPECIALS: [u32; 14] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0xffc5_4321,
        0x7f81_2345,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x0080_0000,
        0x3f80_0000,
        0xbf80_0000,
    ];
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if specials && i % 13 == 5 {
                SPECIALS[(x % SPECIALS.len() as u64) as usize]
            } else {
                // Magnitudes 2^-4..2^4, so sums and sigmoids see every regime.
                let sign = ((x >> 40) & 1) as u32;
                let exp = 123 + (x >> 41) as u32 % 9;
                (sign << 31) | (exp << 23) | (x as u32 & 0x7f_ffff)
            }
        })
        .collect()
}

fn floats(b: &[u32]) -> Vec<f32> {
    b.iter().map(|&w| f32::from_bits(w)).collect()
}

#[derive(Clone, Copy, Debug)]
struct Case {
    t: usize,
    c: usize,
    k: usize,
    d: usize,
    epilogue: Epilogue,
}

impl Case {
    fn past(&self) -> usize {
        (self.k - 1) * self.d
    }
}

/// The composition, by the SFPU interpreter: the window `[state, x]`, each tap's slice times its
/// row, summed in tap order, then the epilogue's ops.
fn oracle(case: Case, x: &[u32], state: &[u32], taps: &[u32]) -> Vec<u32> {
    let Case { t, c, k, d, .. } = case;
    assert_eq!(state.len(), case.past() * c);
    let window: Vec<f32> = floats(state).into_iter().chain(floats(x)).collect();
    let slice = |j: usize| window[j * d * c..(j * d + t) * c].to_vec();
    let tap = |j: usize| floats(&taps[j * c..(j + 1) * c]);
    let mul = |a: &[f32], b: &[f32]| reference(kind::MUL, 0.0, a, Some(b), t, c);
    let mut acc = mul(&slice(0), &tap(0));
    for j in 1..k {
        let p = mul(&slice(j), &tap(j));
        acc = reference(kind::ADD, 0.0, &acc, Some(&p), t, c);
    }
    let y = match case.epilogue {
        Epilogue::None => acc,
        Epilogue::Silu => {
            let s = reference(kind_sfpu::SIGMOID, 0.0, &acc, None, t, c);
            reference(kind::MUL, 0.0, &acc, Some(&s), t, c)
        }
        Epilogue::Residual(scale) => {
            let sum = reference(kind::ADD, 0.0, &acc, Some(&floats(x)), t, c);
            reference(kind_sfpu::DIV_SCALAR, scale, &sum, None, t, c)
        }
    };
    y.iter().map(|v| v.to_bits()).collect()
}

/// The inputs of `case`: `x`, the state, the taps.
fn inputs(case: Case, specials: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let seed = (case.t * 131 + case.c * 7 + case.k * 3 + case.d) as u64;
    (
        data(seed, case.t * case.c, specials),
        data(seed + 1, case.past() * case.c, specials),
        data(seed + 2, case.k * case.c, specials),
    )
}

fn device(
    s: &mut Session<Transport<'_>>,
    case: Case,
    x: &[u32],
    st: &[u32],
    w: &[u32],
) -> Vec<u32> {
    let Case {
        t,
        c,
        k,
        d,
        epilogue,
    } = case;
    let tx = s.upload_bits(x, t, c, Elem::F32).unwrap();
    let ts = s.upload_bits(st, case.past(), c, Elem::F32).unwrap();
    let tw = s.upload_bits(w, k, c, Elem::F32).unwrap();
    for t in [&tx, &ts, &tw] {
        t.set_pad(Pad::Undefined);
    }
    let pads = [tx.pad(), ts.pad(), tw.pad()];
    let out = s.causal_conv(&tx, &ts, &tw, d, epilogue).unwrap();
    // Undefined wherever a tile holds padding (a tensor of whole tiles has none to claim).
    let ragged = t % 32 != 0 || c % 32 != 0;
    assert_eq!(out.pad(), if ragged { Pad::Undefined } else { Pad::Zero });
    assert_eq!([tx.pad(), ts.pad(), tw.pad()], pads, "the inputs' claims");
    let got = s
        .download(&out)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    for t in [out, tx, ts, tw] {
        s.free(t).unwrap();
    }
    got
}

fn first_mismatch(got: &[u32], want: &[u32], c: usize) -> Option<String> {
    got.iter().zip(want).position(|(g, w)| g != w).map(|i| {
        format!(
            "row {} col {}: {:#010x}, want {:#010x}",
            i / c,
            i % c,
            got[i],
            want[i]
        )
    })
}

const CASES: [Case; 10] = [
    // One token: the state's rows and `x`'s one.
    Case {
        t: 1,
        c: 70,
        k: 4,
        d: 3,
        epilogue: Epilogue::Silu,
    },
    Case {
        t: 1,
        c: 64,
        k: 4,
        d: 1,
        epilogue: Epilogue::Silu,
    },
    // A tile row, whole tiles.
    Case {
        t: 32,
        c: 64,
        k: 4,
        d: 1,
        epilogue: Epilogue::Silu,
    },
    // Several, the n-gram layer's dilation, ragged columns.
    Case {
        t: 128,
        c: 70,
        k: 4,
        d: 3,
        epilogue: Epilogue::Silu,
    },
    // Ragged rows and columns, no epilogue.
    Case {
        t: 37,
        c: 50,
        k: 4,
        d: 1,
        epilogue: Epilogue::None,
    },
    // A prompt chunk's rows.
    Case {
        t: 1024,
        c: 64,
        k: 4,
        d: 1,
        epilogue: Epilogue::Silu,
    },
    Case {
        t: 1000,
        c: 40,
        k: 4,
        d: 3,
        epilogue: Epilogue::Silu,
    },
    // Inkling's residual form, three taps.
    Case {
        t: 100,
        c: 48,
        k: 3,
        d: 1,
        epilogue: Epilogue::Residual(2.0),
    },
    // Two taps; a state of the 32 rows the op takes at most.
    Case {
        t: 64,
        c: 32,
        k: 2,
        d: 1,
        epilogue: Epilogue::None,
    },
    Case {
        t: 70,
        c: 33,
        k: 3,
        d: 16,
        epilogue: Epilogue::Silu,
    },
];

#[test]
fn every_shape_is_the_composition_bit_for_bit() {
    with_session(4, |s| {
        for case in CASES {
            let (x, st, w) = inputs(case, true);
            let got = device(s, case, &x, &st, &w);
            let want = oracle(case, &x, &st, &w);
            assert_eq!(got.len(), want.len());
            if let Some(m) = first_mismatch(&got, &want, case.c) {
                panic!("{case:?}: {m}");
            }
        }
    });
}

/// A wrong tap, a wrong shift and a stale state each change the output, so equal bits above say
/// each was right.
#[test]
fn wrong_taps_shifts_and_states_are_caught() {
    with_session(2, |s| {
        for case in [CASES[3], CASES[2]] {
            let (x, st, w) = inputs(case, false);
            let got = device(s, case, &x, &st, &w);
            assert_eq!(got, oracle(case, &x, &st, &w), "{case:?}");
            let c = case.c;
            let reversed: Vec<u32> = (0..case.k)
                .rev()
                .flat_map(|j| w[j * c..(j + 1) * c].to_vec())
                .collect();
            assert_ne!(got, oracle(case, &x, &st, &reversed), "wrong tap");
            let zeros = vec![0; st.len()];
            assert_ne!(got, oracle(case, &x, &zeros, &w), "stale state");
            let other = Case {
                d: if case.d == 1 { 2 } else { 1 },
                ..case
            };
            let past = other.past();
            let st2: Vec<u32> = if past <= case.past() {
                st[(case.past() - past) * c..].to_vec()
            } else {
                vec![0; (past - case.past()) * c]
                    .into_iter()
                    .chain(st.iter().copied())
                    .collect()
            };
            assert_ne!(got, oracle(other, &x, &st2, &w), "wrong dilation");
        }
    });
}

/// A ragged output's padding is undefined; a sum over its columns reads only its datums.
#[test]
fn a_ragged_output_chains_into_a_sum() {
    use tt_kernels::sfpu::reduce::{self, Axis, ReduceOp};
    with_session(2, |s| {
        let case = CASES[4];
        let (x, st, w) = inputs(case, false);
        let (t, c) = (case.t, case.c);
        let tx = s.upload_bits(&x, t, c, Elem::F32).unwrap();
        let ts = s.upload_bits(&st, case.past(), c, Elem::F32).unwrap();
        let tw = s.upload_bits(&w, case.k, c, Elem::F32).unwrap();
        let out = s.causal_conv(&tx, &ts, &tw, case.d, case.epilogue).unwrap();
        let sum = s.reduce(&out, ReduceOp::Sum, Axis::Cols).unwrap();
        let got: Vec<u32> = s
            .download(&sum)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let y = floats(&oracle(case, &x, &st, &w));
        let want: Vec<u32> = reduce::reference(ReduceOp::Sum, Axis::Cols, &y, t, c)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(got, want);
    });
}

#[test]
fn shapes_the_op_does_not_take_are_refused() {
    with_session(1, |s| {
        let x = s.upload(&vec![1.0; 64 * 32], 64, 32).unwrap();
        let st3 = s.upload(&vec![1.0; 3 * 32], 3, 32).unwrap();
        let st4 = s.upload(&vec![1.0; 4 * 32], 4, 32).unwrap();
        let w4 = s.upload(&vec![1.0; 4 * 32], 4, 32).unwrap();
        let w5 = s.upload(&vec![1.0; 5 * 32], 5, 32).unwrap();
        let wide = s.upload(&vec![1.0; 4 * 64], 4, 64).unwrap();
        let int = s.upload_bits(&vec![1; 64 * 32], 64, 32, Elem::I32).unwrap();
        assert!(s.causal_conv(&x, &st4, &w5, 1, Epilogue::None).is_err());
        assert!(s.causal_conv(&x, &st4, &w4, 1, Epilogue::None).is_err());
        assert!(s.causal_conv(&x, &st3, &wide, 1, Epilogue::None).is_err());
        assert!(s.causal_conv(&int, &st3, &w4, 1, Epilogue::None).is_err());
        assert!(s.causal_conv(&x, &st3, &w4, 0, Epilogue::None).is_err());
        assert!(s.causal_conv(&x, &st3, &w4, 1, Epilogue::None).is_ok());
    });
}

/// Which of the models' convolutions a step runs.
#[derive(Clone, Copy, Debug)]
enum Model {
    /// Gated DeltaNet's (`short_conv::silu`), kernel 4.
    Silu,
    /// Inkling's (`short_conv::residual`), kernel 4.
    Residual,
    /// Qwen4's n-gram layer's: kernel 4 at dilation 3, `silu`, composed as `PleLayer::convolve`
    /// composes it.
    Dilated,
}

mod models {
    use super::*;
    use burn::tensor::{backend::Backend, DType, Int, Tensor, TensorData};
    use tt_models::short_conv;

    pub(super) fn up<B: Backend>(v: &[u32], shape: [usize; 3], d: &B::Device) -> Tensor<B, 3> {
        Tensor::<B, 3>::from_data(TensorData::new(floats(v), shape), (d, DType::F32))
    }

    pub(super) fn host<B: Backend>(t: Tensor<B, 3>) -> Vec<u32> {
        t.into_data()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// One chunk of `model` over `x` (`[1, t, c]`), the state advanced (to `carry`'s rows of the
    /// window, where given), with the one op on or off.
    pub(super) fn step<B: Backend>(
        model: Model,
        x: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        taps: Tensor<B, 3>,
        carry: Option<&Tensor<B, 1, Int>>,
    ) -> Tensor<B, 3> {
        match model {
            Model::Silu => short_conv::silu(x, state, taps, carry),
            Model::Residual => short_conv::residual(x, state, taps, None, 5f64.sqrt(), carry),
            Model::Dilated => {
                let [n, t, c] = x.dims();
                let (k, d) = (taps.dims()[1], 3);
                let epilogue = burn_tt::ConvEpilogue::Silu;
                if let Some(y) = burn_tt::causal_conv(&x, state, &taps, d, epilogue) {
                    short_conv::advance_past(state, x, carry);
                    return y;
                }
                let padded = short_conv::window(state, x);
                let at = |j: usize| padded.clone().slice([0..n, j * d..j * d + t, 0..c]);
                let tap = |j: usize| taps.clone().slice([0..1, j..j + 1, 0..c]);
                let mut out = at(0) * tap(0);
                for j in 1..k {
                    out = out + at(j) * tap(j);
                }
                *state = match carry {
                    Some(rows) => padded.select(1, rows.clone()),
                    None => padded.narrow(1, t, (k - 1) * d),
                };
                burn::tensor::activation::silu(out)
            }
        }
    }
}

/// The models' convolutions take the one op on `TtBackend` and on `Tt` (burn-fusion, a custom op
/// in its stream), bit for bit the composition's outputs and next states, with and without a
/// padded chunk's carried rows, and download nothing.
#[test]
fn the_models_convolutions_take_the_one_op_bit_for_bit() {
    use burn::tensor::{backend::Backend, Int, Tensor, TensorData};
    use burn_tt::{Tt, TtBackend, TtDevice};
    use tt_tests::burn_device::{with_device, Config};

    fn run<B: Backend<Device = TtDevice>>(d: &TtDevice) {
        for (model, t, c, padded) in [
            (Model::Silu, 37, 70, false),
            (Model::Silu, 64, 64, true),
            (Model::Residual, 40, 48, true),
            (Model::Dilated, 50, 40, false),
            (Model::Dilated, 70, 40, true),
        ] {
            let (k, dil) = match model {
                Model::Dilated => (4, 3),
                _ => (4, 1),
            };
            let past = (k - 1) * dil;
            let case = Case {
                t,
                c,
                k,
                d: dil,
                epilogue: Epilogue::None,
            };
            let (x, st, w) = inputs(case, true);
            // A padded chunk's last real row, and the window rows after it that become the state.
            let last = t - 6;
            let rows: Vec<i64> = (0..past as i64).map(|m| (last + 1) as i64 + m).collect();
            let go = |on: bool| {
                burn_tt::set_causal_conv(on);
                let mut state = models::up::<B>(&st, [1, past, c], d);
                let carry = padded.then(|| {
                    Tensor::<B, 1, Int>::from_data(TensorData::new(rows.clone(), [past]), d)
                });
                // Every thread's counts: on `Tt` the op runs where the fusion stream runs it.
                let count = |r: &burn_tt::Report, f: fn(&burn_tt::OpStat) -> u64| {
                    r.0.iter().map(f).sum::<u64>()
                };
                let convs = |r: &burn_tt::Report| r.op("conv/causal").map_or(0, |s| s.calls);
                let before = burn_tt::report();
                let y = models::step(
                    model,
                    models::up::<B>(&x, [1, t, c], d),
                    &mut state,
                    models::up::<B>(&w, [1, k, c], d),
                    carry.as_ref(),
                );
                B::sync(d).unwrap();
                let after = burn_tt::report();
                let ops = convs(&after) - convs(&before);
                let downloads = count(&after, |s| s.downloads) - count(&before, |s| s.downloads);
                (models::host(y), models::host(state), ops, downloads)
            };
            let (y_on, s_on, ops, downloads) = go(true);
            let (y_off, s_off, none, _) = go(false);
            burn_tt::set_causal_conv(true);
            let what = format!("{model:?} t {t} c {c} carried {padded}");
            assert_eq!((ops, none), (1, 0), "{what}: one op, and none turned off");
            assert_eq!(downloads, 0, "{what}: downloads");
            assert_eq!(y_on, y_off, "{what}: the output against the composition");
            assert_eq!(s_on, s_off, "{what}: the state against the composition");
        }
    }
    let config = Config {
        tiles: Some(burn_tt::TileChoice::Count(4)),
        budget: 1 << 40,
        ..Config::default()
    };
    with_device(config, |d| {
        run::<TtBackend>(&d);
        run::<Tt>(&d);
    });
}
