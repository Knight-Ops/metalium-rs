//! Attention with an additive bias and sink logits as one op (`burn_tt::attention_sinks`,
//! `tt_kernels::attention::Softmax::BiasSink`; `docs/guide/attention.md`): a key/value
//! head's query rows, their scores, bias, mask, softmax with a sink term and `P V` on one unit,
//! where the composition (`tt_models::attention_sinks`) runs ~16 ops.
//!
//! **Bit for bit the composition** (`burn_tt::set_attention_rows(false)`) on a decode step's
//! shapes: multi-head and grouped (query rows folded a key/value head), `head_dim` 32, 64 and 128,
//! one to three position tiles, keys and values F32 and BF16 (a BF16 cache, read as it lies), the
//! sink logits as a projection's row and as a column. The data has full mantissas, signed zeros,
//! subnormals and extremes; the masked positions' keys and values hold NaN and infinities; the
//! sinks include ones that dominate their row (`e` underflowing to zero), `-inf` (no sink term),
//! and a row whose every position is masked (its output the sink's zeros). Compared as bits.
//!
//! **The op is the one that ran:** the report charges `attention/sinks` with it on, and nothing
//! with it off.
//!
//! **Negative control:** the composition with the sink left out of the denominator (a plain
//! softmax of the biased scores) gives other bits wherever a sink is finite: equal bits here say
//! the sink term was computed, not only the rest.

use burn::tensor::{Bool, DType, Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_models::attention_sinks::{attention_sinks, SinkAttention};
use tt_tests::burn_device::{assert_native_model, with_device, Config};

fn values(seed: u64, n: usize, extremes: bool) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 97 {
                5 => -0.0,
                11 => 0.0,
                23 => f32::from_bits(0x0000_1234),
                41 if extremes => 37.5,
                67 if extremes => -52.25,
                _ => ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0,
            }
        })
        .collect()
}

fn resident<const D: usize>(
    d: &burn_tt::TtDevice,
    shape: [usize; D],
    data: Vec<f32>,
) -> Tensor<TtBackend, D> {
    let x = Tensor::<TtBackend, D>::from_data(TensorData::new(data, shape), d);
    let _ = (x.clone() * 1.0).sum().into_data();
    x
}

fn bits(t: Tensor<TtBackend, 4>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

struct Case {
    what: String,
    q: Tensor<TtBackend, 4>,
    k: Tensor<TtBackend, 4>,
    v: Tensor<TtBackend, 4>,
    mask: Tensor<TtBackend, 4, Bool>,
    bias: Tensor<TtBackend, 4>,
    sink: Tensor<TtBackend, 4>,
    scale: f64,
}

impl Case {
    fn reads(&self) -> SinkAttention<TtBackend> {
        SinkAttention {
            q: self.q.clone(),
            k: self.k.clone(),
            v: self.v.clone(),
            mask: self.mask.clone(),
            bias: self.bias.clone(),
            sink: self.sink.clone(),
            scale: self.scale,
        }
    }
}

/// `heads` query heads over `kv` key/value heads of `dim`, `len` positions of which the first
/// `live` are attended (none: every position masked), one query row a head.
#[allow(clippy::too_many_arguments)]
fn case(
    d: &burn_tt::TtDevice,
    heads: usize,
    kv: usize,
    dim: usize,
    len: usize,
    live: usize,
    seed: u64,
    bf16: bool,
    sink_row: bool,
    extreme_bias: bool,
) -> Case {
    let q = resident(d, [1, heads, 1, dim], values(seed, heads * dim, false));
    let cache = |s: u64, extremes: bool| {
        let mut data = values(s, len * kv * dim, extremes);
        for (i, x) in data.iter_mut().enumerate() {
            if i / (kv * dim) >= live {
                *x = match i % 4 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => 3.0e38,
                };
            }
        }
        let t = resident(d, [1, len, kv * dim], data)
            .reshape([1, len, kv, dim])
            .swap_dims(1, 2);
        if bf16 {
            t.cast(DType::BF16)
        } else {
            t
        }
    };
    let (k, v) = (cache(seed + 1, false), cache(seed + 2, true));
    let later: Vec<bool> = (0..len).map(|p| p >= live).collect();
    let mask = Tensor::<TtBackend, 4, Bool>::from_data(TensorData::new(later, [1, 1, 1, len]), d);
    let bias = resident(
        d,
        [1, heads, 1, len],
        values(seed + 3, heads * len, extreme_bias),
    );
    // Sinks: ordinary, dominant (their row's `e` underflows), and `-inf` (no sink term).
    let sinks: Vec<f32> = (0..heads)
        .map(|h| match h % 4 {
            1 => 120.0,
            3 => f32::NEG_INFINITY,
            _ => values(seed + 4 + h as u64, 1, false)[0],
        })
        .collect();
    let sink = if sink_row {
        // A projection's output row, viewed `[1, heads, 1, 1]`.
        resident(d, [1, 1, heads], sinks).reshape([1, heads, 1, 1])
    } else {
        resident(d, [1, heads, 1, 1], sinks)
    };
    Case {
        what: format!(
            "{heads} heads over {kv}, d {dim}, {len} positions, {live} live, {} KV, sinks as a {}",
            if bf16 { "BF16" } else { "F32" },
            if sink_row { "row" } else { "column" }
        ),
        q,
        k,
        v,
        mask,
        bias,
        sink,
        scale: (dim as f64).powf(-0.5),
    }
}

/// The attention's bits and the jobs charged to `attention/sinks`.
fn run(c: &Case, one_op: bool) -> (Vec<u32>, u64) {
    burn_tt::set_attention_rows(one_op);
    let call = || attention_sinks(c.reads());
    let _ = bits(call());
    let (out, report) = burn_tt::with_report(call);
    burn_tt::set_attention_rows(true);
    assert_native_model(&report);
    (
        bits(out),
        report.op("attention/sinks").map_or(0, |s| s.jobs),
    )
}

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        ..Config::default()
    }
}

#[test]
fn attention_with_sinks_is_the_composition_bit_for_bit() {
    with_device(config(), |d| {
        let mut seed = 1;
        // BF16 keys and values on silicon only: ttsim refuses the BF16 pack that makes them
        // (`docs/learnings/ttsim-divergence.md`, PACR mode `0x105`).
        let bf16 = cfg!(feature = "silicon");
        for (heads, kv, dim, len, live, bf16, sink_row) in [
            (4, 4, 32, 32, 20, false, true),
            (6, 2, 64, 64, 64, false, true),
            (6, 2, 128, 64, 37, bf16, true),
            (24, 8, 128, 64, 64, bf16, true),
            (24, 8, 128, 64, 64, false, true),
            (8, 4, 64, 96, 70, false, false),
            (3, 1, 128, 32, 0, false, true),
        ] {
            seed += 10;
            let c = case(&d, heads, kv, dim, len, live, seed, bf16, sink_row, true);
            let (fused, ran) = run(&c, true);
            let (composed, ran_off) = run(&c, false);
            assert!(ran > 0, "{}: the op ran", c.what);
            assert_eq!(ran_off, 0, "{}: turned off", c.what);
            if let Some(i) = fused.iter().zip(&composed).position(|(a, b)| a != b) {
                panic!(
                    "{}: element {i}: {:#010x} against the composition's {:#010x}",
                    c.what, fused[i], composed[i]
                );
            }
        }
    });
}

/// The negative control: the sink left out of the denominator changes the bits wherever a sink is
/// finite and within reach of its row's maximum (the bias here without extremes, which would put
/// `exp(sink - top)` below an ulp of the sum), so the equality above holds the sink term.
#[test]
fn the_sink_term_changes_the_bits() {
    with_device(config(), |d| {
        let c = case(&d, 6, 2, 64, 64, 50, 7, false, true, false);
        let (fused, _) = run(&c, true);
        let [b, h, t, l] = c.bias.dims();
        let k = tt_models::nn::repeat_kv(c.k.clone(), h / c.k.dims()[1]);
        let v = tt_models::nn::repeat_kv(c.v.clone(), h / c.v.dims()[1]);
        let scores = c.q.clone().matmul(k.swap_dims(2, 3)).mul_scalar(c.scale) + c.bias.clone();
        let scores = scores.mask_fill(c.mask.clone().expand([b, h, t, l]), f32::NEG_INFINITY);
        let top = scores.clone().max_dim(3);
        let e = (scores - top.expand([b, h, t, l])).exp();
        let no_sink = bits((e.clone() / e.sum_dim(3).expand([b, h, t, l])).matmul(v));
        let dv = c.v.dims()[3];
        let differs =
            (0..h).filter(|&i| fused[i * dv..(i + 1) * dv] != no_sink[i * dv..(i + 1) * dv]);
        // Heads `h % 4 == 3` have no sink (`-inf`); every other head's row differs.
        assert_eq!(
            differs.collect::<Vec<_>>(),
            (0..h).filter(|i| i % 4 != 3).collect::<Vec<_>>()
        );
    });
}

/// The fallback the fusion stream's executor takes where the op does not apply
/// (`burn_tt::attention_sinks_folded`, a key/value head's query rows folded) is the model's
/// composition over its query heads, bit for bit: a product's row is its query row's alone and
/// the reductions are a row's.
#[test]
fn the_folded_composition_is_the_composition_bit_for_bit() {
    with_device(config(), |d| {
        for (heads, kv, dim, len, live) in
            [(6, 2, 64, 64, 50), (24, 8, 128, 64, 64), (4, 4, 32, 32, 9)]
        {
            let c = case(&d, heads, kv, dim, len, live, 31, false, false, true);
            let groups = heads / kv;
            let fold = |x: Tensor<TtBackend, 4>, cols: usize| x.reshape([1, kv, groups, cols]);
            let folded = bits(
                burn_tt::attention_sinks_folded(
                    fold(c.q.clone(), dim),
                    c.k.clone(),
                    c.v.clone(),
                    c.mask.clone(),
                    fold(c.bias.clone(), len),
                    fold(c.sink.clone(), 1),
                    c.scale,
                )
                .reshape([1, heads, 1, dim]),
            );
            let (composed, _) = run(&c, false);
            assert_eq!(folded, composed, "{}", c.what);
        }
    });
}

/// On `burn_tt::Tt` (burn-fusion over `TtBackend`) the op is a custom op in the fusion stream,
/// run on `TtBackend` where the stream reaches it: bit for bit the composition there.
#[test]
fn in_the_fusion_stream_it_is_the_composition_bit_for_bit() {
    use burn_tt::Tt;
    with_device(config(), |d| {
        let c = case(&d, 6, 2, 64, 64, 50, 41, false, true, true);
        let tt4 = |t: &Tensor<TtBackend, 4>| Tensor::<Tt, 4>::from_data(t.clone().into_data(), &d);
        let mask = Tensor::<Tt, 4, Bool>::from_data(c.mask.clone().into_data(), &d);
        let call = || {
            attention_sinks(SinkAttention {
                q: tt4(&c.q),
                k: tt4(&c.k),
                v: tt4(&c.v),
                mask: mask.clone(),
                bias: tt4(&c.bias),
                sink: tt4(&c.sink),
                scale: c.scale,
            })
        };
        let bits_tt = |t: Tensor<Tt, 4>| -> Vec<u32> {
            t.into_data()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        let fused = bits_tt(call());
        burn_tt::set_attention_rows(false);
        let composed = bits_tt(call());
        burn_tt::set_attention_rows(true);
        assert_eq!(fused, composed);
        assert_eq!(fused, run(&c, true).0, "and `TtBackend`'s");
    });
}
