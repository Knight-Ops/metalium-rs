//! Low-rank adapters on the host: what they add, their gradients, and that they alone are trained and saved.
//!
//! The oracle of the gradients has no adapter in it. With `W' = W + s A B` in the weight itself, the chain rule gives
//! `dA = s dW' B^T` and `dB = s A^T dW'`, where `dW'` is the plain gradient of the merged model's weight.

use burn::backend::Autodiff;
use burn::module::{AutodiffModule, Module};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::record::{BinBytesRecorder, FullPrecisionSettings, Recorder};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_models::llama::{Llama, LlamaConfig, LlamaLora, Target};
use tt_models::lora::LoraConfig;

type Ad = Autodiff<Flex>;

/// Grouped-query attention: 4 query heads over 2 key/value heads.
const GROUPED: LlamaConfig = LlamaConfig {
    hidden: 32,
    heads: 4,
    kv_heads: 2,
    head_dim: 8,
    ff: 48,
    vocab: 50,
    layers: 2,
    rope_theta: 10_000.0,
    eps: 1e-5,
    tied_head: true,
};
const APART: LlamaConfig = LlamaConfig {
    kv_heads: 4,
    tied_head: false,
    ..GROUPED
};
const LORA: LoraConfig = LoraConfig {
    rank: 3,
    alpha: 6.0,
};
const N: usize = 2;
const T: usize = 7;

fn tokens<B: Backend<Device = FlexDevice>>(seed: usize) -> Tensor<B, 2, Int> {
    let ids: Vec<i32> = (0..N * T)
        .map(|i| ((i * 17 + seed * 5) % 50) as i32)
        .collect();
    Tensor::from_data(TensorData::new(ids, [N, T]), &FlexDevice)
}

/// A model whose weights are drawn: a module draws each when it is first read, so two clones of a new one are two
/// models.
fn made(c: &LlamaConfig) -> Llama<Ad> {
    let model = Llama::new(c, &FlexDevice);
    model.logits(tokens(0), None);
    model
}

fn loss(model: &Llama<Ad>, adapters: Option<&LlamaLora<Ad>>) -> Tensor<Ad, 1> {
    let logits = model.logits(tokens(0), adapters);
    let targets = tokens(1).reshape([N * T]);
    CrossEntropyLossConfig::new()
        .init(&FlexDevice)
        .forward(logits.reshape([N * T, 50]), targets)
}

fn values<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().to_vec().unwrap()
}

/// Adapters beside every projection, whose `B` is no longer zero.
fn filled(c: &LlamaConfig) -> LlamaLora<Ad> {
    struct Fill;
    impl burn::module::ModuleMapper<Ad> for Fill {
        fn map_float<const D: usize>(
            &mut self,
            p: burn::module::Param<Tensor<Ad, D>>,
        ) -> burn::module::Param<Tensor<Ad, D>> {
            p.map(|t| {
                let noise = burn::tensor::Distribution::Uniform(-0.3, 0.3);
                Tensor::from_inner(t.inner().random_like(noise)).require_grad()
            })
        }
    }
    LlamaLora::new(c, LORA, &Target::ALL, &FlexDevice).map(&mut Fill)
}

/// `|a - b| / |b|`, Euclidean.
fn off(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum = |f: &dyn Fn(usize) -> f64| (0..a.len()).map(f).map(|x| x * x).sum::<f64>().sqrt();
    let size = sum(&|i| f64::from(b[i]));
    assert!(size > 0.0, "nothing to compare with");
    sum(&|i| f64::from(a[i]) - f64::from(b[i])) / size
}

/// Both sides are the same few hundred F32 roundings in another order: 1e-6 or less when it was measured. A wrong
/// factor, transpose or missing term is off by whole units.
const ROUNDING: f64 = 1e-5;

#[test]
fn every_position_gives_what_a_cached_pass_gives_there() {
    for c in [GROUPED, APART] {
        let model = Llama::<Flex>::new(&c, &FlexDevice);
        let ids = tokens::<Flex>(3);
        let all = model.logits(ids.clone(), None);
        for (n, t) in [(0, 1), (0, T), (1, 4), (1, T)] {
            let mut cache = model.cache(T, DType::F32, &FlexDevice);
            let last = model.forward(ids.clone().slice([n..n + 1, 0..t]), &mut cache, DType::F32);
            let here = all.clone().slice([n..n + 1, t - 1..t, 0..c.vocab]);
            let worst = off(&values(here), &values(last));
            assert!(worst < ROUNDING, "sequence {n}, {t} tokens: {worst:e}");
        }
    }
}

#[test]
fn a_new_adapter_adds_nothing_and_a_trained_one_is_its_merged_weight() {
    for c in [GROUPED, APART] {
        let model = Llama::<Ad>::new(&c, &FlexDevice);
        let plain = values(model.logits(tokens(0), None));
        let new = LlamaLora::new(&c, LORA, &Target::ALL, &FlexDevice);
        let worst = off(&values(model.logits(tokens(0), Some(&new))), &plain);
        assert!(worst < ROUNDING, "a new adapter: {worst:e}");
        let adapters = filled(&c);
        let beside = values(model.logits(tokens(0), Some(&adapters)));
        assert!(off(&beside, &plain) > 0.01, "the adapters add something");
        let merged = values(model.merged(&adapters).logits(tokens(0), None));
        let worst = off(&beside, &merged);
        assert!(worst < ROUNDING, "{worst:e}");
    }
}

#[test]
fn an_adapter_s_gradients_follow_from_the_merged_weight_s() {
    for c in [GROUPED, APART] {
        let model = made(&c);
        let adapters = filled(&c);
        let frozen = model.clone().no_grad();
        let grads = loss(&frozen, Some(&adapters)).backward();
        let merged = model.merged(&adapters);
        let whole = loss(&merged, None).backward();
        for (layer, lora) in adapters.layers.iter().enumerate() {
            let weights = merged.projections(layer);
            let all = [
                &lora.q_proj,
                &lora.k_proj,
                &lora.v_proj,
                &lora.o_proj,
                &lora.gate_proj,
                &lora.up_proj,
                &lora.down_proj,
            ];
            for (i, (adapter, weight)) in all.into_iter().zip(weights).enumerate() {
                let adapter = adapter.as_ref().unwrap();
                let (a, b) = (adapter.a.val(), adapter.b.val());
                let dw = weight.grad(&whole).unwrap();
                let s = LORA.alpha / LORA.rank as f64;
                let da = dw.clone().matmul(b.clone().inner().transpose()) * s;
                let db = a.clone().inner().transpose().matmul(dw) * s;
                let (got_a, got_b) = (a.grad(&grads).unwrap(), b.grad(&grads).unwrap());
                let worst = [
                    off(&values(got_a), &values(da.clone())),
                    off(&values(got_b), &values(db)),
                ];
                eprintln!("layer {layer}, {:?}: {worst:?}", Target::ALL[i]);
                assert!(
                    worst.iter().all(|&w| w < ROUNDING),
                    "layer {layer}, {:?}: {worst:?}",
                    Target::ALL[i]
                );
                // Control: the bound tells a gradient without its scale from the right one.
                assert!(off(&values(da.clone() / s), &values(da)) > ROUNDING);
            }
        }
    }
}

#[test]
fn training_moves_the_adapters_alone_and_their_record_is_all_it_takes_to_go_on() {
    let model = Llama::<Ad>::new(&GROUPED, &FlexDevice).no_grad();
    let weights = || [0, 1].map(|l| model.projections(l).map(values));
    let before = weights();
    let new = || LlamaLora::<Ad>::new(&GROUPED, LORA, &[Target::Q, Target::V], &FlexDevice);
    let mut adapters = new();
    let mut optim = AdamWConfig::new().init();
    let at = |a: &LlamaLora<Ad>| loss(&model, Some(a)).into_scalar();
    let first = at(&adapters);
    for _ in 0..30 {
        let grads = loss(&model, Some(&adapters)).backward();
        let grads = GradientsParams::from_grads(grads, &adapters);
        adapters = optim.step(1e-2, adapters, grads);
    }
    let last = at(&adapters);
    assert!(last < 0.9 * first, "{first} -> {last}");
    assert!(weights() == before, "a frozen weight moved");

    // Two adapters a layer, `[32, 3]` with `[3, 32]` and `[32, 3]` with `[3, 16]`.
    assert_eq!(adapters.num_params(), 2 * (3 * (32 + 32) + 3 * (32 + 16)));
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let saved = recorder.record(adapters.clone().into_record(), ()).unwrap();
    let loaded = new().load_record(recorder.load(saved, &FlexDevice).unwrap());
    let all = |a: &LlamaLora<Ad>| {
        let of = |l: &Option<tt_models::lora::Lora<Ad>>| {
            l.as_ref().map(|l| [values(l.a.val()), values(l.b.val())])
        };
        let layers = a.layers.iter();
        layers
            .map(|l| [of(&l.q_proj), of(&l.v_proj)])
            .collect::<Vec<_>>()
    };
    assert!(all(&loaded) == all(&adapters), "a record of other adapters");
    // Without gradients, as it is used once trained.
    let valid = model.valid().logits(tokens(0), Some(&loaded.valid()));
    let worst = off(
        &values(valid),
        &values(model.logits(tokens(0), Some(&loaded))),
    );
    assert!(worst < ROUNDING, "{worst:e}");
}
