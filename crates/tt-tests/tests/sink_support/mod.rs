//! The tensors the gates of attention with sinks read (`step281`, `step332`, `step366`).
//! Each gate includes it with `mod sink_support;` and uses what it needs.
#![allow(dead_code)]

use burn::tensor::{Bool, DType, Tensor, TensorData};
use burn_tt::TtBackend;
use tt_models::attention_sinks::SinkAttention;
use tt_tests::burn_device::made_resident;
use tt_tests::data::attention_floats;

/// The tensors of one attention with a sink term.
pub struct Case {
    pub what: String,
    pub q: Tensor<TtBackend, 4>,
    pub k: Tensor<TtBackend, 4>,
    pub v: Tensor<TtBackend, 4>,
    pub mask: Tensor<TtBackend, 4, Bool>,
    pub bias: Tensor<TtBackend, 4>,
    pub sink: Tensor<TtBackend, 4>,
    pub scale: f64,
}

impl Case {
    /// The attention's arguments, for one call.
    pub fn reads(&self) -> SinkAttention<TtBackend> {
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

/// `heads` query heads over `kv` key/value heads of `dim`, `len` positions of which `lo..hi` are
/// attended, `t` query rows a head: row `r` sees `lo..hi - (t - 1 - r)`, a chunk's causal ends
/// (one row: a decode step).
#[allow(clippy::too_many_arguments)]
pub fn case(
    d: &burn_tt::TtDevice,
    heads: usize,
    kv: usize,
    dim: usize,
    len: usize,
    t: usize,
    [lo, hi]: [usize; 2],
    seed: u64,
    bf16: bool,
) -> Case {
    let q = made_resident(
        d,
        [1, heads, t, dim],
        attention_floats(seed, heads * t * dim, false),
    );
    let seen = |p: usize| p >= lo && p < hi;
    let cache = |s: u64, extremes: bool| {
        let mut data = attention_floats(s, len * kv * dim, extremes);
        for (i, x) in data.iter_mut().enumerate() {
            if !seen(i / (kv * dim)) {
                *x = if i % 2 == 0 { 3.0e38 } else { -2.5e38 };
            }
        }
        let t = made_resident(d, [1, len, kv * dim], data)
            .reshape([1, len, kv, dim])
            .swap_dims(1, 2);
        if bf16 {
            t.cast(DType::BF16)
        } else {
            t
        }
    };
    let (k, v) = (cache(seed + 1, false), cache(seed + 2, true));
    let masked: Vec<bool> = (0..t * len)
        .map(|i| {
            let (r, p) = (i / len, i % len);
            !(seen(p) && p + (t - 1 - r) < hi)
        })
        .collect();
    let mask = Tensor::<TtBackend, 4, Bool>::from_data(TensorData::new(masked, [1, 1, t, len]), d);
    let bias = made_resident(
        d,
        [1, heads, t, len],
        attention_floats(seed + 3, heads * t * len, true),
    );
    let sinks: Vec<f32> = (0..heads * t)
        .map(|i| match (i / t) % 4 {
            1 => 120.0,
            3 if hi > lo => f32::NEG_INFINITY,
            _ => attention_floats(seed + 4 + i as u64, 1, false)[0],
        })
        .collect();
    let sink = made_resident(d, [1, heads, t, 1], sinks);
    Case {
        what: format!(
            "{heads} heads over {kv}, d {dim}, {len} positions, {t} rows, {lo}..{hi} seen, {} KV",
            if bf16 { "BF16" } else { "F32" }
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
