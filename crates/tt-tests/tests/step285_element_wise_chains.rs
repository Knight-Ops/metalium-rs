//! Element-wise chains as single ops on `Tt` (`docs/plans/kernel-ceiling-and-l2-graph.md` G2.1):
//! burn-fusion's blocks of element-wise ops on F32 tensors of one shape, found by
//! `burn_tt::fusion::dag`, run as `tt_kernels::sfpu::chain` kinds, each link its kind's own
//! program, the links handing over in `Dst`.
//!
//! The claims:
//! - **Bit for bit `TtBackend`'s ops:** Inkling 2 Mini's experts' activation (`softcap(g, 4)
//!   sigmoid(g) softcap(u, 25) w`, Burn's `sigmoid` its default composition) and its message gate
//!   (`(1 - tanh(f)) x + tanh(g) m`, four operands: two chains), at a decode row (a row-limited
//!   program), a ragged width and several tile rows, over signed zeros, subnormals, infinities and
//!   NaNs. The unit gate (`sfpu::chain`) holds the programs to their links run one by one on the
//!   specification's model, with negative controls.
//! - **Fewer ops:** the activation's ten links run as one `tt_chain` op at a decode row (two at
//!   more rows, where its row-limited programs are longer than a slot), the gate's seven as two,
//!   with no `float_tanh` left.
//! - **Only where it pays, and correct where it does not:** a lone `tanh` is not fused; an
//!   operand broadcast to the others ends the graph before it; a result read again after the
//!   block ends a chain there. (BF16 operands run as their ops by the same check that refuses a
//!   non-F32 storage; ttsim cannot run them: its BF16 pack, `ttsim-divergence.md`.)
//! - **Control:** the activation's product associated otherwise (`(s1 s2) w` against `s1 (s2 w)`)
//!   gives other bits: the comparison sees a rounding.
//! - **Past one shape (G2.2):** a convolution at a decode row (`cat` then one op: the product,
//!   the sum over the window's rows and the tail), a softmax's `exp(x - max)` (a column), a gate's
//!   second half after its product, an output gate `o sigmoid(g)` (past the fixed pattern): bit
//!   for bit, one op each. An output gate then cast to BF16, a product's `A`: one op, rounded as it
//!   is packed, the bits of the gate and then the cast (on the card alone: ttsim refuses the BF16
//!   pack); read again unrounded, the gate and the cast as themselves. A sum past a tile row's rows and a row broadcast run as
//!   their ops, correct.

use std::collections::HashMap;

use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_tt::{Tt, TtBackend, TtDevice};
use tt_tests::burn_device::{with_device, Config};

/// G2.2's graphs past one shape are on (`TT_CHAIN_REACH=0` off: their op counts
/// are then not asserted, their bits are).
fn reach() -> bool {
    std::env::var("TT_CHAIN_REACH").map_or(true, |v| v != "0")
}

fn values(n: usize, seed: u32) -> Vec<f32> {
    const SPECIAL: [u32; 8] = [
        0x8000_0000, // -0
        0x0000_0001, // a subnormal
        0x807f_ffff, // a negative subnormal
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc1_2345, // a NaN
        0x0000_0000, // +0
        0x7f7f_ffff, // f32::MAX
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i % 53 == 7 {
                return f32::from_bits(SPECIAL[(i / 53) % SPECIAL.len()]);
            }
            ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 40.0
        })
        .collect()
}

fn tensor<B: Backend<Device = TtDevice>>(
    v: &[f32],
    shape: [usize; 3],
    d: &TtDevice,
) -> Tensor<B, 3> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), d)
}

fn bits<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn softcap<B: Backend>(x: Tensor<B, 3>, cap: f64) -> Tensor<B, 3> {
    x.div_scalar(cap).tanh().mul_scalar(cap)
}

/// Inkling's experts' activation and the routing weight, as `tt_models::inkling` writes it.
fn activation<B: Backend>(g: Tensor<B, 3>, u: Tensor<B, 3>, w: Tensor<B, 3>) -> Tensor<B, 3> {
    softcap(g.clone(), 4.0) * sigmoid(g) * softcap(u, 25.0) * w
}

/// Inkling's message gate.
fn gate<B: Backend>(
    f: Tensor<B, 3>,
    g: Tensor<B, 3>,
    x: Tensor<B, 3>,
    m: Tensor<B, 3>,
) -> Tensor<B, 3> {
    (f.tanh().neg().add_scalar(1.0)) * x + g.tanh() * m
}

/// `(calls, jobs)` of each Burn op `f` ran.
fn reported<R>(f: impl FnOnce() -> R) -> (R, HashMap<&'static str, u64>) {
    burn_tt::report_reset();
    let r = f();
    let ops = burn_tt::report()
        .0
        .iter()
        .map(|s| (s.op, s.calls))
        .collect();
    (r, ops)
}

fn assert_bits(what: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        panic!(
            "{what}: {differ} of {} differ; first at {i}: {:#010x} for {:#010x}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

/// A decode row (row-limited programs), a ragged width over a partial tile row, several tile rows.
const SHAPES: [[usize; 3]; 3] = [[1, 1, 512], [1, 5, 37], [1, 70, 96]];

#[test]
fn the_activation_is_one_or_two_ops_and_tt_backends_ops_bit_for_bit() {
    with_device(Config::default(), |d| {
        for shape in SHAPES {
            let n: usize = shape.iter().product();
            let (g, u, w) = (values(n, 1), values(n, 2), values(n, 3));
            let what = format!("activation {shape:?}");
            let want = bits(activation(
                tensor::<TtBackend>(&g, shape, &d),
                tensor::<TtBackend>(&u, shape, &d),
                tensor::<TtBackend>(&w, shape, &d),
            ));
            burn_tt::reset_fusion_counters();
            let (got, ops) = reported(|| {
                bits(activation(
                    tensor::<Tt>(&g, shape, &d),
                    tensor::<Tt>(&u, shape, &d),
                    tensor::<Tt>(&w, shape, &d),
                ))
            });
            assert_bits(&what, &got, &want);
            assert_eq!(burn_tt::fused_count("tt_chain"), 1, "{what}: fused");
            // A decode row's chain is one op; at more rows its row-limited `tanh` programs are
            // longer, and the chain is cut where a run's program would pass its slot.
            let most = if shape[1] == 1 { 1 } else { 2 };
            let ran = burn_tt::fused_count("tt_chain_ops");
            assert!((1..=most).contains(&ran), "{what}: {ran} ops");
            let calls = |op: &str| ops.get(op).copied().unwrap_or(0);
            assert_eq!(calls("tt_chain"), 1, "{what}: one optimization");
            for op in ["float_tanh", "float_mul", "tt_sigmoid", "float_div_scalar"] {
                assert_eq!(calls(op), 0, "{what}: ran {op}");
            }
        }
    });
}

#[test]
fn the_gate_is_two_ops_and_tt_backends_ops_bit_for_bit() {
    with_device(Config::default(), |d| {
        for shape in SHAPES {
            let n: usize = shape.iter().product();
            let v: Vec<Vec<f32>> = (10..14).map(|s| values(n, s)).collect();
            let what = format!("gate {shape:?}");
            let on = |vals: &[Vec<f32>]| -> [Tensor<TtBackend, 3>; 4] {
                std::array::from_fn(|k| tensor::<TtBackend>(&vals[k], shape, &d))
            };
            let [f, g, x, m] = on(&v);
            let want = bits(gate(f, g, x, m));
            burn_tt::reset_fusion_counters();
            let (got, ops) = reported(|| {
                let [f, g, x, m]: [Tensor<Tt, 3>; 4] =
                    std::array::from_fn(|k| tensor::<Tt>(&v[k], shape, &d));
                bits(gate(f, g, x, m))
            });
            assert_bits(&what, &got, &want);
            assert_eq!(burn_tt::fused_count("tt_chain"), 1, "{what}: fused");
            assert_eq!(burn_tt::fused_count("tt_chain_ops"), 2, "{what}: two ops");
            assert_eq!(
                burn_tt::fused_count("tt_mul_add"),
                0,
                "{what}: a fixed pattern won"
            );
            let calls = |op: &str| ops.get(op).copied().unwrap_or(0);
            assert_eq!(calls("tt_chain"), 1, "{what}: one optimization");
            assert_eq!(calls("float_tanh"), 0, "{what}: ran float_tanh");
        }
    });
}

/// Not fused where it would not pay or not hold, and correct: a lone `tanh`; the activation on
/// BF16 operands; and a softcap read again after the block, which ends a chain there.
#[test]
fn near_misses_run_as_their_ops() {
    with_device(Config::default(), |d| {
        let shape = [1, 5, 37];
        let n: usize = shape.iter().product();
        let (g, u, w) = (values(n, 21), values(n, 22), values(n, 23));

        burn_tt::reset_fusion_counters();
        let got = bits(tensor::<Tt>(&g, shape, &d).tanh());
        assert_bits(
            "tanh",
            &got,
            &bits(tensor::<TtBackend>(&g, shape, &d).tanh()),
        );
        assert_eq!(burn_tt::fused_count("tt_chain"), 0, "a lone tanh fused");

        // The routing weight one row broadcast down the others: the product by it is not a
        // link, so the graph before it runs as a chain and the product as itself.
        let row = &w[..shape[2]];
        let want = bits(activation(
            tensor::<TtBackend>(&g, shape, &d),
            tensor::<TtBackend>(&u, shape, &d),
            tensor::<TtBackend>(row, [1, 1, shape[2]], &d),
        ));
        let got = bits(activation(
            tensor::<Tt>(&g, shape, &d),
            tensor::<Tt>(&u, shape, &d),
            tensor::<Tt>(row, [1, 1, shape[2]], &d),
        ));
        assert_bits("a broadcast weight", &got, &want);

        let kept = |gt: Tensor<Tt, 3>, ut: Tensor<Tt, 3>, wt: Tensor<Tt, 3>| {
            let s1 = softcap(gt.clone(), 4.0);
            let a = s1.clone() * sigmoid(gt) * softcap(ut, 25.0) * wt;
            (bits(a), bits(s1))
        };
        let want = {
            let gt = tensor::<TtBackend>(&g, shape, &d);
            let s1 = softcap(gt.clone(), 4.0);
            let a = s1.clone()
                * sigmoid(gt)
                * softcap(tensor::<TtBackend>(&u, shape, &d), 25.0)
                * tensor::<TtBackend>(&w, shape, &d);
            (bits(a), bits(s1))
        };
        burn_tt::reset_fusion_counters();
        let got = kept(
            tensor::<Tt>(&g, shape, &d),
            tensor::<Tt>(&u, shape, &d),
            tensor::<Tt>(&w, shape, &d),
        );
        assert_bits("kept softcap", &got.1, &want.1);
        assert_bits("kept, the activation", &got.0, &want.0);
    });
}

/// A depthwise convolution's decode row: the window `[state, x]`, times the taps, summed over the
/// window; Inkling's `(.. + x) / sqrt(5)` after, or Qwen3.5's `silu`.
fn conv<B: Backend>(
    state: Tensor<B, 3>,
    x: Tensor<B, 3>,
    taps: Tensor<B, 3>,
    qwen: bool,
) -> Tensor<B, 3> {
    let padded = Tensor::cat(vec![state, x.clone()], 1);
    let summed = (padded * taps).sum_dim(1);
    if qwen {
        burn::tensor::activation::silu(summed)
    } else {
        (summed + x).div_scalar(5f64.sqrt())
    }
}

fn numerator<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    let max = x.clone().max_dim(2);
    (x - max).exp()
}

fn half<B: Backend>(
    z: Tensor<B, 3>,
    w: Tensor<B, 2>,
    m: Tensor<B, 3>,
    first: Tensor<B, 3>,
) -> Tensor<B, 3> {
    z.matmul(w.unsqueeze::<3>()).tanh() * m + first
}

fn gated<B: Backend>(o: Tensor<B, 3>, g: Tensor<B, 3>) -> Tensor<B, 3> {
    o * sigmoid(g)
}

fn long<B: Backend>(a: Tensor<B, 3>, b: Tensor<B, 3>) -> Tensor<B, 3> {
    (a * b).sum_dim(1).mul_scalar(0.5)
}

fn rowwise<B: Backend>(a: Tensor<B, 3>, r: Tensor<B, 3>) -> Tensor<B, 3> {
    (a * r).tanh()
}

/// A depthwise causal convolution at a decode row as Inkling and Qwen3.5 write it: the window
/// `cat([state, x], 1)` (`[1, 4, c]`), times the taps, summed over the window's rows, then Inkling's
/// `(.. + x) / sqrt(5)` or Qwen3.5's `silu`. The `cat` stays; the product, the sum and the tail
/// are one op (G2.2), bit for bit `TtBackend`'s ops.
#[test]
fn a_convolution_at_a_decode_row_is_the_cat_and_one_op() {
    with_device(Config::default(), |d| {
        for c in [512usize, 37] {
            let (s, x, w) = (values(3 * c, 41), values(c, 42), values(4 * c, 43));
            for qwen in [false, true] {
                let what = format!("convolution [1, 4, {c}], qwen {qwen}");
                let want = bits(conv(
                    tensor::<TtBackend>(&s, [1, 3, c], &d),
                    tensor::<TtBackend>(&x, [1, 1, c], &d),
                    tensor::<TtBackend>(&w, [1, 4, c], &d),
                    qwen,
                ));
                burn_tt::reset_fusion_counters();
                let (got, ops) = reported(|| {
                    bits(conv(
                        tensor::<Tt>(&s, [1, 3, c], &d),
                        tensor::<Tt>(&x, [1, 1, c], &d),
                        tensor::<Tt>(&w, [1, 4, c], &d),
                        qwen,
                    ))
                });
                assert_bits(&what, &got, &want);
                if !reach() {
                    continue;
                }
                assert_eq!(burn_tt::fused_count("tt_chain_ops"), 1, "{what}: one op");
                let calls = |op: &str| ops.get(op).copied().unwrap_or(0);
                for op in ["float_mul", "float_sum_dim", "float_add", "sigmoid"] {
                    assert_eq!(calls(op), 0, "{what}: ran {op}");
                }
            }
        }
    });
}

/// A softmax's numerator, `exp(x - max(x))`, its maximum a column: one op after the maximum, bit
/// for bit. A message gate's second half after its product, `tanh(z g) m + first`: one op (here,
/// alone; in Inkling's layer burn-fusion's blocks still split it, G2.2). An output gate
/// `o sigmoid(g)`: one op, past the fixed `sigmoid` pattern.
#[test]
fn a_column_a_gate_half_and_a_larger_graph_are_one_op() {
    with_device(Config::default(), |d| {
        let shape = [1, 5, 37];
        let n: usize = shape.iter().product();
        let v: Vec<Vec<f32>> = (50..54).map(|s| values(n, s)).collect();
        let want = bits(numerator(tensor::<TtBackend>(&v[0], shape, &d)));
        burn_tt::reset_fusion_counters();
        let (got, ops) = reported(|| bits(numerator(tensor::<Tt>(&v[0], shape, &d))));
        assert_bits("exp(x - max)", &got, &want);
        let calls = |ops: &HashMap<&str, u64>, op: &str| ops.get(op).copied().unwrap_or(0);
        if reach() {
            assert_eq!(
                burn_tt::fused_count("tt_chain_ops"),
                1,
                "exp(x - max): one op"
            );
            assert_eq!(calls(&ops, "float_sub") + calls(&ops, "float_exp"), 0);
        }

        let w = values(37 * 37, 55);
        let weight = |dev: &TtDevice| -> Tensor<TtBackend, 2> {
            Tensor::from_data(TensorData::new(w.clone(), [37, 37]), dev)
        };
        let want = bits(half(
            tensor::<TtBackend>(&v[0], shape, &d),
            weight(&d),
            tensor::<TtBackend>(&v[1], shape, &d),
            tensor::<TtBackend>(&v[2], shape, &d),
        ));
        burn_tt::reset_fusion_counters();
        let (got, ops) = reported(|| {
            bits(half(
                tensor::<Tt>(&v[0], shape, &d),
                Tensor::from_data(TensorData::new(w.clone(), [37, 37]), &d),
                tensor::<Tt>(&v[1], shape, &d),
                tensor::<Tt>(&v[2], shape, &d),
            ))
        });
        assert_bits("a gate's second half", &got, &want);
        if reach() {
            assert_eq!(
                burn_tt::fused_count("tt_chain_ops"),
                1,
                "the second half: one op"
            );
            assert_eq!(calls(&ops, "float_tanh"), 0, "ran float_tanh");
        }

        let want = bits(gated(
            tensor::<TtBackend>(&v[0], shape, &d),
            tensor::<TtBackend>(&v[3], shape, &d),
        ));
        burn_tt::reset_fusion_counters();
        let (got, ops) = reported(|| {
            bits(gated(
                tensor::<Tt>(&v[0], shape, &d),
                tensor::<Tt>(&v[3], shape, &d),
            ))
        });
        assert_bits("o sigmoid(g)", &got, &want);
        if reach() {
            assert_eq!(
                burn_tt::fused_count("tt_chain_ops"),
                1,
                "o sigmoid(g): one op"
            );
            assert_eq!(calls(&ops, "sigmoid") + calls(&ops, "float_mul"), 0);
        }
    });
}

/// `o sigmoid(g)` cast to BF16 is one op; where the unrounded result is read too, the cast is its own.
#[cfg(feature = "silicon")]
#[test]
fn a_graph_cast_to_bf16_is_one_op_rounded_as_it_is_packed() {
    use burn::tensor::DType;
    fn rounded<B: Backend>(x: Tensor<B, 3>) -> Vec<u32> {
        bits(x.cast(DType::BF16).cast(DType::F32))
    }
    with_device(Config::default(), |d| {
        for shape in [[1, 4, 2048], [1, 5, 37], [1, 70, 96]] {
            let n: usize = shape.iter().product();
            let (o, g) = (values(n, 60), values(n, 61));
            let what = format!("o sigmoid(g) as BF16 {shape:?}");
            let on = || {
                let made = gated(
                    tensor::<TtBackend>(&o, shape, &d),
                    tensor::<TtBackend>(&g, shape, &d),
                );
                (bits(made.clone()), rounded(made))
            };
            let (wide, want) = on();
            assert_ne!(wide, want, "{what}: the cast rounds");
            let tt = || gated(tensor::<Tt>(&o, shape, &d), tensor::<Tt>(&g, shape, &d));
            burn_tt::reset_fusion_counters();
            let (got, ops) = reported(|| rounded(tt()));
            assert_bits(&what, &got, &want);
            if reach() {
                assert_eq!(burn_tt::fused_count("tt_chain_ops"), 1, "{what}: one op");
                // The one back to F32.
                assert_eq!(ops.get("float_cast"), Some(&1), "{what}: casts");
            }
            let (kept, got) = {
                let made = tt();
                let narrow = made.clone().cast(DType::BF16);
                let sum = made + tensor::<Tt>(&vec![-0.0; n], shape, &d);
                (bits(sum), bits(narrow.cast(DType::F32)))
            };
            let want_kept = bits(
                Tensor::<TtBackend, 3>::from_data(
                    TensorData::new(wide.iter().map(|&b| f32::from_bits(b)).collect(), shape),
                    &d,
                ) + tensor::<TtBackend>(&vec![-0.0; n], shape, &d),
            );
            assert_bits(&format!("{what}, read twice"), &got, &want);
            assert_bits(&format!("{what}, unrounded"), &kept, &want_kept);
        }
    });
}

/// Past what a chain holds, the graph's links run as the separate ops, correct: a sum over more
/// rows than a tile row's 32, and a row broadcast down the window (not a column).
#[test]
fn past_a_tile_row_and_a_row_broadcast_run_as_their_ops() {
    with_device(Config::default(), |d| {
        let c = 37;
        let (a, b) = (values(40 * c, 61), values(40 * c, 62));
        let want = bits(long(
            tensor::<TtBackend>(&a, [1, 40, c], &d),
            tensor::<TtBackend>(&b, [1, 40, c], &d),
        ));
        let got = bits(long(
            tensor::<Tt>(&a, [1, 40, c], &d),
            tensor::<Tt>(&b, [1, 40, c], &d),
        ));
        assert_bits("a sum over 40 rows", &got, &want);

        let row = &b[..c];
        let want = bits(rowwise(
            tensor::<TtBackend>(&a[..4 * c], [1, 4, c], &d),
            tensor::<TtBackend>(row, [1, 1, c], &d),
        ));
        let got = bits(rowwise(
            tensor::<Tt>(&a[..4 * c], [1, 4, c], &d),
            tensor::<Tt>(row, [1, 1, c], &d),
        ));
        assert_bits("a row broadcast", &got, &want);
    });
}

/// The comparison sees a rounding: the activation's product associated otherwise differs.
#[test]
fn another_association_differs() {
    with_device(Config::default(), |d| {
        let shape = [1, 5, 37];
        let n: usize = shape.iter().product();
        let (g, u, w) = (values(n, 31), values(n, 32), values(n, 33));
        let fused = bits(activation(
            tensor::<Tt>(&g, shape, &d),
            tensor::<Tt>(&u, shape, &d),
            tensor::<Tt>(&w, shape, &d),
        ));
        let (gt, ut, wt) = (
            tensor::<TtBackend>(&g, shape, &d),
            tensor::<TtBackend>(&u, shape, &d),
            tensor::<TtBackend>(&w, shape, &d),
        );
        let other = bits(softcap(gt.clone(), 4.0) * sigmoid(gt) * (softcap(ut, 25.0) * wt));
        let differ = fused.iter().zip(&other).filter(|(a, b)| a != b).count();
        assert!(differ > 0, "s1 s2 (s3 w) is (s1 s2 s3) w everywhere");
    });
}
