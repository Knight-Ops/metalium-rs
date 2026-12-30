//! The causal depthwise convolution as one op
//! (`tt_kernels::causal_conv`, `Session::causal_conv`): `y[i] = sum_j taps[j] [state, x][i + j d]`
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
//! - **A column window read where it lies** (`Session::causal_conv_cols`): a slice of a wider
//!   tensor's columns (Gated DeltaNet's convolution inputs, the first part of its joined input
//!   projection) is the op on a copy of the slice, bit for bit, with no copy made.
//! - **The padded chunk's carry as one op** (`Session::conv_carry`, `burn_tt::window_rows`): the
//!   next state is the window's rows `last + 1 .. last + 1 + past`, bit for bit, whether they
//!   come from `x` (from a column window too), from the state, or both (a chunk of fewer real rows
//!   than the state), ragged columns included; through the models, the same state as the
//!   composition's `select`s and `mask_where`, one op and nothing downloaded.
//!
//! **Negative controls:** the device's output is not the oracle's with the taps in reverse order
//! (a wrong tap), at another dilation (a wrong shift), or after a zero state (a stale one), nor
//! the window's at another column offset; the carry's is not the window's rows one row on, nor
//! with every row taken from `x`; and an op the card does not take (five taps, a state of the
//! wrong length, an I32 input, a window off a tile column, a carry's indices of the wrong shape)
//! is refused before it runs.
use tt_kernels::{
    causal_conv::{carry_index, Cols, Epilogue},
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
    let out = tt_tests::kept::runs_again(s, "a causal convolution", |s| {
        s.causal_conv(&tx, &ts, &tw, d, epilogue).unwrap()
    });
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
    use burn::tensor::{backend::Backend, DType, Tensor, TensorData};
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
        carry: Option<&short_conv::Carry<B>>,
    ) -> Tensor<B, 3> {
        match model {
            Model::Silu => short_conv::silu(x, state, taps, &short_conv::After::carry(carry)),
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
                    Some(rows) => padded.select(1, rows.rows.clone()),
                    None => padded.narrow(1, t, (k - 1) * d),
                };
                burn::tensor::activation::silu(out)
            }
        }
    }
}

/// The models' convolutions take the one op on `TtBackend` and on `Tt` (burn-fusion, a custom op
/// in its stream), bit for bit the composition's outputs and next states, with and without a
/// padded chunk's carried rows (from `x`, or from the state and `x` for a chunk shorter than the
/// state), and download nothing. Where `x` is a tile-aligned column slice of a wider tensor (the
/// joined input projection's part), the convolution and the carry read it where it lies: no copy.
/// A padded chunk's state is one op too.
#[test]
fn the_models_convolutions_take_the_one_op_bit_for_bit() {
    use burn::tensor::{backend::Backend, Bool, Int, Tensor, TensorData};
    use burn_tt::{Tt, TtBackend, TtDevice};

    /// Jobs that materialise a view (a copy of the slice).
    fn copies() -> u64 {
        burn_tt::device_time()
            .iter()
            .filter(|(k, _, _)| {
                matches!(*k, "copy_blocks" | "repack" | "repack_many" | "split_row")
            })
            .map(|(_, n, _)| n)
            .sum()
    }
    use tt_tests::burn_device::{with_device, Config};

    /// `[model, t, c, carried: the chunk's last real row, x's columns of a wider tensor: (its
    /// width, the slice's first column)]`.
    type Row = (Model, usize, usize, Option<usize>, Option<(usize, usize)>);
    fn run<B: Backend<Device = TtDevice>>(d: &TtDevice) {
        let rows_of: [Row; 9] = [
            (Model::Silu, 37, 70, None, None),
            (Model::Silu, 64, 64, Some(58), None),
            (Model::Residual, 40, 48, Some(34), None),
            (Model::Dilated, 50, 40, None, None),
            (Model::Dilated, 70, 40, Some(64), None),
            // A slice of the joined projection: the state from `x`, from both, a ragged edge.
            (Model::Silu, 96, 64, Some(90), Some((160, 32))),
            (Model::Silu, 40, 64, Some(0), Some((128, 64))),
            (Model::Dilated, 70, 40, Some(3), Some((104, 64))),
            (Model::Silu, 1024, 96, Some(700), Some((224, 0))),
        ];
        for (model, t, c, padded, wide) in rows_of {
            let (k, dil) = match model {
                Model::Dilated => (4, 3),
                _ => (4, 1),
            };
            let past = (k - 1) * dil;
            let (width, first) = wide.unwrap_or((c, 0));
            let case = Case {
                t,
                c: width,
                k,
                d: dil,
                epilogue: Epilogue::None,
            };
            let (x, _, _) = inputs(case, true);
            let (_, st, w) = inputs(Case { c, ..case }, true);
            // A padded chunk's last real row, and the window rows after it that become the state.
            let rows: Option<Vec<i64>> =
                padded.map(|last| (0..past as i64).map(|m| (last + 1) as i64 + m).collect());
            let go = |on: bool| {
                burn_tt::set_causal_conv(on);
                let mut state = models::up::<B>(&st, [1, past, c], d);
                let carry = rows.as_ref().map(|rows| {
                    burn_tt::WindowRows::new(Tensor::<B, 1, Int>::from_data(
                        TensorData::new(rows.clone(), [past]),
                        d,
                    ))
                });
                // Every thread's counts: on `Tt` the op runs where the fusion stream runs it.
                let count = |r: &burn_tt::Report, f: fn(&burn_tt::OpStat) -> u64| {
                    r.0.iter().map(f).sum::<u64>()
                };
                let stat = |r: &burn_tt::Report, op: &str| r.op(op).map_or(0, |s| s.calls);
                // The wide tensor on the card (a mask fill of nothing keeps every bit), so the slice
                // is a view of its buffer, as the joined projection's part is.
                let mut xw = models::up::<B>(&x, [1, t, width], d);
                if wide.is_some() {
                    let none = TensorData::new(vec![false; t * width], [1, t, width]);
                    xw = xw.mask_fill(Tensor::<B, 3, Bool>::from_data(none, d), 0.0);
                    B::sync(d).unwrap();
                }
                let copied = copies();
                let before = burn_tt::report();
                let xs = xw.slice([0..1, 0..t, first..first + c]);
                let y = models::step(
                    model,
                    xs,
                    &mut state,
                    models::up::<B>(&w, [1, k, c], d),
                    carry.as_ref(),
                );
                B::sync(d).unwrap();
                let after = burn_tt::report();
                let delta = |op| stat(&after, op) - stat(&before, op);
                let downloads = count(&after, |s| s.downloads) - count(&before, |s| s.downloads);
                let ops = (delta("conv/causal"), delta("conv/carry"));
                let copied = copies() - copied;
                (
                    models::host(y),
                    models::host(state),
                    (ops, copied),
                    downloads,
                )
            };
            let (y_on, s_on, (ops, copied), downloads) = go(true);
            let (y_off, s_off, (none, _), _) = go(false);
            burn_tt::set_causal_conv(true);
            let what = format!("{model:?} t {t} c {c} carried {padded:?} of {wide:?}");
            let carried = u64::from(padded.is_some());
            assert_eq!(
                (ops, none),
                ((1, carried), (0, 0)),
                "{what}: one op and the carry's, and none turned off"
            );
            // A slice the op and the carry read where it lies: no copy of it.
            if wide.is_some() {
                assert_eq!(copied, 0, "{what}: a copy of the slice");
            }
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

/// `x`'s columns `first..first + c` of a `[t, width]` matrix.
fn columns(x: &[u32], width: usize, first: usize, c: usize) -> Vec<u32> {
    x.chunks(width)
        .flat_map(|r| r[first..first + c].to_vec())
        .collect()
}

/// A column window of a wider tensor is the op on a copy of it, bit for bit: in the middle of
/// the tensor and at its ragged edge, every epilogue. The same window at another column offset
/// is not (the window is where it says).
#[test]
fn a_column_window_is_read_where_it_lies() {
    with_session(4, |s| {
        for (case, width, first) in [
            (CASES[5], 160, 64),
            (CASES[3], 134, 64),
            (CASES[7], 80, 32),
            (CASES[4], 50 + 96, 96),
        ] {
            let wide = Case { c: width, ..case };
            let (xw, _, _) = inputs(wide, true);
            let (_, st, w) = inputs(case, true);
            let x = columns(&xw, width, first, case.c);
            let tx = s.upload_bits(&xw, case.t, width, Elem::F32).unwrap();
            let ts = s.upload_bits(&st, case.past(), case.c, Elem::F32).unwrap();
            let tw = s.upload_bits(&w, case.k, case.c, Elem::F32).unwrap();
            let cols = Cols {
                first,
                cols: case.c,
            };
            let out = s
                .causal_conv_cols(&tx, Some(cols), &ts, &tw, case.d, case.epilogue)
                .unwrap();
            let got: Vec<u32> = s
                .download(&out)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            s.free(out).unwrap();
            let want = oracle(case, &x, &st, &w);
            if let Some(m) = first_mismatch(&got, &want, case.c) {
                panic!("{case:?} of {width} from {first}: {m}");
            }
            let left = columns(&xw, width, first - 32, case.c);
            assert_ne!(
                got,
                oracle(case, &left, &st, &w),
                "{case:?}: the window one tile left"
            );
            // Off a tile column, or past the tensor: refused.
            for bad in [
                Cols {
                    first: first + 16,
                    ..cols
                },
                Cols {
                    first: width,
                    cols: 32,
                },
            ] {
                assert!(s
                    .causal_conv_cols(&tx, Some(bad), &ts, &tw, case.d, case.epilogue)
                    .is_err());
            }
            for t in [tx, ts, tw] {
                s.free(t).unwrap();
            }
        }
    });
}

/// The carry's oracle: rows `rows` of the window `[state, x]`.
fn window_rows(rows: &[i64], x: &[u32], st: &[u32], c: usize) -> Vec<u32> {
    let window: Vec<u32> = st.iter().chain(x).copied().collect();
    rows.iter()
        .flat_map(|&r| window[r as usize * c..(r as usize + 1) * c].to_vec())
        .collect()
}

/// The carry is the window's rows, bit for bit: all from `x` (a chunk's last rows, its first, a
/// window of a wider `x`), from the state and `x` (a chunk of fewer real rows than the state), the
/// state's 3 and 9 rows, whole and ragged columns, wide enough for several groups a unit.
/// Rows one on, or every row from `x`, give another state; indices of the wrong shape are refused.
#[test]
fn the_carry_is_the_windows_rows_bit_for_bit() {
    with_session(4, |s| {
        // `(t, c, past, last, x's width and window's first column)`.
        for (t, c, past, last, wide) in [
            (64, 64, 3, 63, None),
            (64, 64, 3, 2, None),
            (64, 64, 3, 0, None),
            (37, 70, 3, 20, None),
            (1024, 96, 3, 1000, Some((224, 64))),
            (70, 40, 9, 3, Some((104, 64))),
            (70, 40, 9, 69, None),
            (100, 600, 9, 50, Some((696, 96))),
            (40, 33, 30, 10, None),
        ] {
            let (width, first) = wide.unwrap_or((c, 0));
            let xw = data((t * 7 + c + past) as u64, t * width, true);
            let st = data((t + c * 3 + past) as u64, past * c, true);
            let x = columns(&xw, width, first, c);
            let rows: Vec<i64> = (0..past as i64).map(|m| (last + 1) as i64 + m).collect();
            let tx = s.upload_bits(&xw, t, width, Elem::F32).unwrap();
            let ts = s.upload_bits(&st, past, c, Elem::F32).unwrap();
            let cols = wide.map(|_| Cols { first, cols: c });
            let mut carry = |index: &[i32]| -> Vec<u32> {
                let bits: Vec<u32> = index.iter().map(|&v| v as u32).collect();
                let ti = s.upload_bits(&bits, past + 2, 32, Elem::I32).unwrap();
                let out = s.conv_carry(&tx, cols, &ts, &ti).unwrap();
                assert_eq!(out.pad(), Pad::Undefined, "a carry's padding");
                let got = s
                    .download(&out)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                s.free(out).unwrap();
                s.free(ti).unwrap();
                got
            };
            let what = format!("t {t} c {c} past {past} last {last} of {wide:?}");
            let got = carry(&carry_index(&rows));
            let want = window_rows(&rows, &x, &st, c);
            if let Some(m) = first_mismatch(&got, &want, c) {
                panic!("{what}: {m}");
            }
            // Negative controls: the rows one on (where there is one more), and every row from `x`.
            if last + 1 < t {
                let on: Vec<i64> = rows.iter().map(|r| r + 1).collect();
                assert_ne!(carry(&carry_index(&on)), want, "{what}: rows one on");
            }
            if (last as i64 + 1) < past as i64 {
                let mut all_x = carry_index(&rows);
                for p in 0..past {
                    for col in 0..32 {
                        all_x[p * 32 + col] = col as i32 + 32;
                    }
                }
                assert_ne!(carry(&all_x), want, "{what}: every row from x");
            }
            for t in [tx, ts] {
                s.free(t).unwrap();
            }
        }
        // Indices of the wrong shape, a state of more rows than the index tile holds: refused.
        let x = s.upload(&vec![1.0; 64 * 32], 64, 32).unwrap();
        let st3 = s.upload(&vec![1.0; 3 * 32], 3, 32).unwrap();
        let st31 = s.upload(&vec![1.0; 31 * 32], 31, 32).unwrap();
        let i4 = s.upload_bits(&vec![0; 4 * 32], 4, 32, Elem::I32).unwrap();
        let i5 = s.upload_bits(&vec![0; 5 * 32], 5, 32, Elem::I32).unwrap();
        let f5 = s.upload(&vec![0.0; 5 * 32], 5, 32).unwrap();
        let i33 = s.upload_bits(&vec![0; 33 * 32], 33, 32, Elem::I32).unwrap();
        assert!(s.conv_carry(&x, None, &st3, &i4).is_err());
        assert!(s.conv_carry(&x, None, &st3, &f5).is_err());
        assert!(s.conv_carry(&x, None, &st31, &i33).is_err());
        assert!(s.conv_carry(&x, None, &st3, &i5).is_ok());
    });
}
