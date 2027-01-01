//! The model read as training reads it: whole sequences with no cache, a logit for every position, and low-rank
//! adapters ([`crate::lora`]) beside its projections.
//!
//! The model and its adapters are two modules. A step on `Autodiff` is given the model with no gradient of its own
//! ([`Llama::for_training`]) and trains [`LlamaLora`]: its optimizer, its record and a traced step's state hold the
//! adapters and nothing of the model.

use burn::module::Module;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::cache::Write;
use super::layer::{folded_causal_mask, normed, part, Pass};
use super::{Llama, LlamaConfig};
use crate::lora::{Lora, LoraConfig};
use crate::rope::Rope;

/// A projection that an adapter can stand beside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

impl Target {
    /// Every projection of a layer.
    pub const ALL: [Target; 7] = {
        use Target::*;
        [Q, K, V, O, Gate, Up, Down]
    };

    /// Its weight's `[inp, out]`.
    fn dims(self, c: &LlamaConfig) -> [usize; 2] {
        let (q, kv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        match self {
            Target::Q => [c.hidden, q],
            Target::K | Target::V => [c.hidden, kv],
            Target::O => [q, c.hidden],
            Target::Gate | Target::Up => [c.hidden, c.ff],
            Target::Down => [c.ff, c.hidden],
        }
    }
}

/// One layer's adapters, each named as the projection it stands beside. `None`: that projection has none.
#[derive(Module, Debug)]
pub struct LayerLora<B: Backend> {
    pub q_proj: Option<Lora<B>>,
    pub k_proj: Option<Lora<B>>,
    pub v_proj: Option<Lora<B>>,
    pub o_proj: Option<Lora<B>>,
    pub gate_proj: Option<Lora<B>>,
    pub up_proj: Option<Lora<B>>,
    pub down_proj: Option<Lora<B>>,
}

/// The adapters of a whole [`Llama`]: what fine-tuning trains and saves.
#[derive(Module, Debug)]
pub struct LlamaLora<B: Backend> {
    pub layers: Vec<LayerLora<B>>,
}

impl<B: Backend> LlamaLora<B> {
    /// Adapters beside the `targets` of every layer of a model of this shape, which add nothing yet ([`Lora::new`]).
    pub fn new(
        model: &LlamaConfig,
        config: LoraConfig,
        targets: &[Target],
        device: &B::Device,
    ) -> Self {
        let layer = |_| {
            let of = |t: Target| {
                let wanted = targets.contains(&t);
                wanted.then(|| Lora::new(t.dims(model), config, device))
            };
            LayerLora {
                q_proj: of(Target::Q),
                k_proj: of(Target::K),
                v_proj: of(Target::V),
                o_proj: of(Target::O),
                gate_proj: of(Target::Gate),
                up_proj: of(Target::Up),
                down_proj: of(Target::Down),
            }
        };
        Self {
            layers: (0..model.layers).map(layer).collect(),
        }
    }
}

impl<B: Backend> Llama<B> {
    /// The logits `[n, t, vocab]` after every position of `tokens` (`[n, t]`, each sequence from position 0), with what
    /// `adapters` add.
    pub fn logits(
        &self,
        tokens: Tensor<B, 2, Int>,
        adapters: Option<&LlamaLora<B>>,
    ) -> Tensor<B, 3> {
        let [n, t] = tokens.dims();
        let cfg = &self.config;
        if let Some(a) = adapters {
            assert_eq!(
                a.layers.len(),
                self.layers.len(),
                "adapters of another depth"
            );
        }
        let device = tokens.device();
        let mut x = self.embed(tokens);
        let rope = Rope::new(0, t, cfg.head_dim, cfg.rope_theta, x.dtype(), &device);
        let groups = cfg.groups();
        let mask = (groups > 1).then(|| folded_causal_mask(groups, t, &device));
        let pass = Pass {
            cfg,
            rope: &rope,
            write: Write::At(0),
            act: None,
            operand: self.operand,
            adapters,
        };
        for (index, layer) in self.layers.iter().enumerate() {
            x = layer.whole(index, x, mask.as_ref(), &pass);
        }
        let x = normed(&self.norm, x).reshape([n * t, cfg.hidden]);
        self.project_out(x).reshape([n, t, cfg.vocab])
    }

    /// The weights of layer `index`'s projections, in [`Target::ALL`]'s order, of a model whose projections are apart.
    pub fn projections(&self, index: usize) -> [Tensor<B, 2>; 7] {
        let (a, m) = (&self.layers[index].self_attn, &self.layers[index].mlp);
        [
            part(a.q_proj.as_ref()),
            part(a.k_proj.as_ref()),
            part(a.v_proj.as_ref()),
            &a.o_proj,
            part(m.gate_proj.as_ref()),
            part(m.up_proj.as_ref()),
            &m.down_proj,
        ]
        .map(|l| l.weight.val())
    }

    /// The model with `adapters` in its weights, which gives [`Llama::logits`]' values with no adapter beside it. Of a
    /// model whose projections are apart and F32, as [`Llama::pretrained`] loads it.
    pub fn merged(mut self, adapters: &LlamaLora<B>) -> Self {
        let put = |into: &mut burn::nn::Linear<B>, adapter: &Option<Lora<B>>| {
            if let Some(adapter) = adapter {
                let weight = into.weight.val();
                assert_eq!(weight.dtype(), DType::F32, "adapters are merged in F32");
                into.weight = burn::module::Param::from_tensor(adapter.merged(weight).detach());
            }
        };
        for (layer, a) in self.layers.iter_mut().zip(&adapters.layers) {
            let (attn, mlp) = (&mut layer.self_attn, &mut layer.mlp);
            for (into, adapter) in [
                (&mut attn.q_proj, &a.q_proj),
                (&mut attn.k_proj, &a.k_proj),
                (&mut attn.v_proj, &a.v_proj),
                (&mut mlp.gate_proj, &a.gate_proj),
                (&mut mlp.up_proj, &a.up_proj),
            ] {
                let apart = part(into.as_ref()).clone();
                put(into.insert(apart), adapter);
            }
            put(&mut attn.o_proj, &a.o_proj);
            put(&mut mlp.down_proj, &a.down_proj);
        }
        self
    }
}

impl<B: burn_tt::storage::StorageBackend> Llama<B> {
    /// The model as a step that trains its adapters reads it under `numerics`: every matrix stored in the contract's
    /// format ([`crate::quant::Plan::for_numerics`]), each once, no weight with a gradient. The projections stay apart,
    /// unlike [`Llama::for_inference`]'s: a split's backward pass pads each part to the whole.
    pub fn for_training(self, numerics: burn_tt::Numerics) -> Self {
        let options = crate::quant::WeightOptions::default();
        let plan = crate::quant::Plan::for_numerics(numerics, options);
        let stream = self.stream_dtype();
        let mut model = crate::quant::apply(self, &plan, &crate::quant::Native).no_grad();
        model.stream = Some(stream);
        model.numerics = Some(numerics);
        model
    }
}
