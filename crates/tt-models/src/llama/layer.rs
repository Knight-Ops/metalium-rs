//! One pre-norm layer: grouped-query attention and the MLP, their projections apart or fused.

use burn::module::{Module, Param};
use burn::nn::{Linear, RmsNorm, RmsNormConfig};
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, DType, Tensor, TensorData};

use super::cache::Write;
use super::config::LlamaConfig;
use super::train::{LayerLora, LlamaLora};
use crate::lora::Lora;
use crate::nn::{linear, project, read_to, repeat_kv, split_columns, write_at, JoinableMlp};
use crate::rope::Rope;

pub(super) fn rms_norm<B: Backend>(cfg: &LlamaConfig, device: &B::Device) -> RmsNorm<B> {
    RmsNormConfig::new(cfg.hidden)
        .with_epsilon(cfg.eps)
        .init(device)
}
#[cfg(doc)]
use super::Llama;
#[cfg(doc)]
use crate::kv_cache::FixedCache;

/// `norm.forward(x)`: on the card one op with its scale where it can be (`burn_tt::rms_norm`, bit
/// for bit the module), else the module.
pub(super) fn normed<B: Backend, const D: usize>(
    norm: &RmsNorm<B>,
    x: Tensor<B, D>,
) -> Tensor<B, D> {
    burn_tt::rms_norm(&x, &norm.gamma.val(), norm.epsilon).unwrap_or_else(|| norm.forward(x))
}

/// [`normed`], rounded once to `operand` where it is given (the dtype the products after it read
/// their activations in): bit for bit `normed(norm, x).cast(operand)`, on the card one op
/// (`burn_tt::rms_norm_as`).
fn normed_as<B: Backend, const D: usize>(
    norm: &RmsNorm<B>,
    x: Tensor<B, D>,
    operand: Option<DType>,
) -> Tensor<B, D> {
    match operand {
        Some(dtype) if dtype != x.dtype() => {
            burn_tt::rms_norm_as(&x, &norm.gamma.val(), norm.epsilon, dtype)
                .unwrap_or_else(|| normed(norm, x).cast(dtype))
        }
        _ => normed(norm, x),
    }
}

#[derive(Module, Debug)]
pub struct SelfAttn<B: Backend> {
    /// The three projections as loaded; `None` once fused into [`SelfAttn::qkv`].
    pub(super) q_proj: Option<Linear<B>>,
    pub(super) k_proj: Option<Linear<B>>,
    pub(super) v_proj: Option<Linear<B>>,
    pub(super) o_proj: Linear<B>,
    /// `q|k|v` as one `[hidden, q + 2 kv]` matrix ([`Llama::fused`]), in place of the three
    /// projections above. `None` as loaded.
    pub(super) qkv: Option<Linear<B>>,
}

/// The projections `parts` as one matrix, their weights concatenated along the outputs, the parts
/// themselves dropped: the fused matrix is the only copy of their weights. `None`, and `parts`
/// untouched, unless every part is present, of one dtype and without a bias.
fn fuse<B: Backend>(parts: &mut [&mut Option<Linear<B>>]) -> Option<Linear<B>> {
    let weights = parts
        .iter()
        .map(|p| p.as_ref().map(|l| (l.weight.val(), l.bias.is_some())))
        .collect::<Option<Vec<_>>>()?;
    let dtype = weights[0].0.dtype();
    if weights.iter().any(|(w, bias)| *bias || w.dtype() != dtype) {
        return None;
    }
    let whole = Tensor::cat(weights.into_iter().map(|(w, _)| w).collect(), 1);
    for p in parts.iter_mut() {
        **p = None;
    }
    Some(Linear {
        weight: Param::from_tensor(whole),
        bias: None,
    })
}

/// A projection of an unfused layer: present unless [`Llama::fused`] replaced it, and a fused
/// layer reads its fused matrix instead.
pub(super) fn part<B: Backend>(p: Option<&Linear<B>>) -> &Linear<B> {
    p.expect("a projection fused away is read only through its fused matrix")
}

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    input_layernorm: RmsNorm<B>,
    pub(super) self_attn: SelfAttn<B>,
    post_attention_layernorm: RmsNorm<B>,
    pub(super) mlp: JoinableMlp<B>,
}

/// A named activation boundary: what each of a layer's products reads passes through it
/// (`"layers.3.attn_in"`, `attn_ctx`, `mlp_in` and `mlp_hidden`), so a precision plan can hold an
/// activation in another format ([`crate::quant`]) and a quantizer can see it (`tt-quant`).
pub type ActFn<B> = std::sync::Arc<dyn Fn(&str, Tensor<B, 3>) -> Tensor<B, 3> + Send + Sync>;

/// [`project`] with its result in `stream` where `x` is in another dtype (a BF16 operand of an F32
/// stream, [`Llama::operand`]): `x`'s values multiplied in the weight's dtype and the result cast
/// to `stream`, bit for bit; on the card one product reading `x` as it lies
/// (`burn_tt::matmul_as`).
pub(crate) fn project_into<B: Backend>(
    x: Tensor<B, 3>,
    linear: &Linear<B>,
    stream: DType,
) -> Tensor<B, 3> {
    if x.dtype() == stream {
        return project(x, linear);
    }
    let weight = linear.weight.val();
    let y = burn_tt::matmul_as(&x, &weight, stream).unwrap_or_else(|| {
        let dtype = weight.dtype();
        Tensor::matmul(x.cast(dtype), weight.unsqueeze()).cast(stream)
    });
    match &linear.bias {
        Some(b) => y + b.val().cast(stream).unsqueeze(),
        None => y,
    }
}

/// What every layer of a pass reads.
pub(super) struct Pass<'a, B: Backend> {
    pub(super) cfg: &'a LlamaConfig,
    pub(super) rope: &'a Rope<B>,
    pub(super) write: Write<'a, B>,
    pub(super) act: Option<&'a ActFn<B>>,
    /// The dtype the products of the norms' and the MLP's outputs read them in, where not the
    /// stream's ([`Llama::operand`]).
    pub(super) operand: Option<DType>,
    /// What is trained beside the projections ([`Llama::logits`]).
    pub(super) adapters: Option<&'a LlamaLora<B>>,
}

impl<B: Backend> Pass<'_, B> {
    /// `t` through the pass's [`ActFn`], under layer `index`'s name for it.
    fn hooked(&self, index: usize, name: &str, t: Tensor<B, 3>) -> Tensor<B, 3> {
        match self.act {
            Some(f) => f(&format!("layers.{index}.{name}"), t),
            None => t,
        }
    }

    fn lora(&self, index: usize) -> Option<&LayerLora<B>> {
        self.adapters.map(|a| &a.layers[index])
    }
}

/// `y`, a projection's product of `x`, with what its adapter adds, where it has one. `x` is kept only for
/// a layer with adapters (`None` for any other), so that no other pass holds it longer.
fn adapted<B: Backend>(
    adapter: Option<&Lora<B>>,
    x: Option<&Tensor<B, 3>>,
    y: Tensor<B, 3>,
) -> Tensor<B, 3> {
    match (adapter, x) {
        (Some(adapter), Some(x)) => adapter.add(x.clone(), y),
        _ => y,
    }
}

impl<B: Backend> Layer<B> {
    pub(super) fn new(cfg: &LlamaConfig, device: &B::Device) -> Self {
        let (h, q, kv) = (
            cfg.hidden,
            cfg.heads * cfg.head_dim,
            cfg.kv_heads * cfg.head_dim,
        );
        Self {
            input_layernorm: rms_norm(cfg, device),
            self_attn: SelfAttn {
                q_proj: Some(linear(h, q, device)),
                k_proj: Some(linear(h, kv, device)),
                v_proj: Some(linear(h, kv, device)),
                o_proj: linear(q, h, device),
                qkv: None,
            },
            post_attention_layernorm: rms_norm(cfg, device),
            mlp: JoinableMlp::new(h, cfg.ff, device),
        }
    }

    /// [`Llama::fused`] for one layer.
    pub(super) fn fuse(&mut self) {
        let a = &mut self.self_attn;
        if a.qkv.is_none() {
            a.qkv = fuse(&mut [&mut a.q_proj, &mut a.k_proj, &mut a.v_proj]);
        }
        let m = &mut self.mlp;
        if m.gate_up.is_none() {
            m.gate_up = fuse(&mut [&mut m.gate_proj, &mut m.up_proj]);
        }
    }

    /// The output of layer `index` for `x`, and its cache's keys and values (`[1, kv_heads,
    /// max_len, head_dim]` for a growing cache, as a [`FixedCache`] stores them for a fixed one)
    /// with this step's written as the pass says.
    pub(super) fn forward(
        &self,
        index: usize,
        x: Tensor<B, 3>,
        [cache_k, cache_v]: [&Tensor<B, 4>; 2],
        pass: &Pass<'_, B>,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let cfg = pass.cfg;
        let (kv_heads, head_dim, groups) = (cfg.kv_heads, cfg.head_dim, cfg.groups());
        let [n, t, _] = x.dims();
        let [q, k, v] = self.projected(index, &x, cache_k.dtype(), pass);

        let (q, new_k, new_v, keys, values, mask, is_causal) = match &pass.write {
            Write::At(start) => {
                let total = start + t;
                let new_k = write_at(cache_k, *start, k);
                let new_v = write_at(cache_v, *start, v);
                let keys = repeat_kv(read_to(&new_k, total), groups);
                let values = repeat_kv(read_to(&new_v, total), groups);
                // A prompt attends causally to itself; one new token attends to everything cached.
                (q, new_k, new_v, keys, values, None, t > 1)
            }
            Write::Fixed { write, mask } => {
                // The new keys and values land where the step writes, every other position kept;
                // each query attends to every position not later than its own. Grouped-query
                // attention reads the cache's own key/value heads: each group of query heads is
                // folded into the rows (query head `h groups + g` is `repeat_kv`'s order, its row
                // `i` is row `g t + i`), so nothing repeats the cache, and each score and each sum
                // is the one `repeat_kv`'s attention computes.
                let new_k = write.write(cache_k.clone(), k);
                let new_v = write.write(cache_v.clone(), v);
                let q = q.reshape([n, kv_heads, groups * t, head_dim]);
                let (keys, values) = (write.attended(new_k.clone()), write.attended(new_v.clone()));
                (q, new_k, new_v, keys, values, Some(mask.clone()), false)
            }
        };
        // Keys and values narrower than the query (a BF16 cache) are read as they lie where the
        // backend's attention takes them (`burn_tt::attention_wide`, bit for bit their widened
        // values'), else widened.
        let (keys, values) = if keys.dtype() == q.dtype() || burn_tt::attention_wide::<B>() {
            (keys, values)
        } else {
            (keys.cast(q.dtype()), values.cast(q.dtype()))
        };
        let out = attention(q, keys, values, mask, None, causal(is_causal));
        (self.finished(index, x, out, pass), [new_k, new_v])
    }

    /// The output of layer `index` for a whole sequence `x` from position 0, with no cache. `mask` is
    /// [`folded_causal_mask`]'s, for a model whose query heads share key/value heads.
    pub(super) fn whole(
        &self,
        index: usize,
        x: Tensor<B, 3>,
        mask: Option<&Tensor<B, 4, Bool>>,
        pass: &Pass<'_, B>,
    ) -> Tensor<B, 3> {
        let [q, k, v] = self.projected(index, &x, x.dtype(), pass);
        let out = match mask {
            None => burn_tt::attention(q, k, v, None, causal(true)),
            Some(mask) => {
                // The query heads of a group folded into the rows, as [`Layer::forward`]'s are.
                let (n, rows, head_dim) = (q.dims()[0], mask.dims()[2], pass.cfg.head_dim);
                let q = q.reshape([n, pass.cfg.kv_heads, rows, head_dim]);
                burn_tt::attention(q, k, v, Some(mask.clone()), causal(false))
            }
        };
        self.finished(index, x, out, pass)
    }

    /// The queries, keys and values (`[n, heads, t, head_dim]`) of `x`, the first two turned by their
    /// positions, the last two in `kv_dtype`: rounded once, after RoPE, where a cache is narrower than
    /// the stream (a BF16 cache, `Llama::for_inference`).
    fn projected(
        &self,
        index: usize,
        x: &Tensor<B, 3>,
        kv_dtype: DType,
        pass: &Pass<'_, B>,
    ) -> [Tensor<B, 4>; 3] {
        let (cfg, rope) = (pass.cfg, pass.rope);
        let (kv_heads, head_dim) = (cfg.kv_heads, cfg.head_dim);
        let [n, t, _] = x.dims();
        let stream = x.dtype();
        let h = pass.hooked(
            index,
            "attn_in",
            normed_as(&self.input_layernorm, x.clone(), pass.operand),
        );
        let a = &self.self_attn;
        let (qw, kvw) = (cfg.heads * head_dim, kv_heads * head_dim);
        let lora = pass.lora(index);
        let read = lora.map(|_| h.clone());
        let [q, k, v] = match &a.qkv {
            Some(qkv) => split_columns(project_into(h, qkv, stream), [qw, kvw, kvw]),
            None => [
                project_into(h.clone(), part(a.q_proj.as_ref()), stream),
                project_into(h.clone(), part(a.k_proj.as_ref()), stream),
                project_into(h, part(a.v_proj.as_ref()), stream),
            ],
        };
        let read = read.as_ref();
        let q = adapted(lora.and_then(|l| l.q_proj.as_ref()), read, q);
        let k = adapted(lora.and_then(|l| l.k_proj.as_ref()), read, k);
        let v = adapted(lora.and_then(|l| l.v_proj.as_ref()), read, v);
        let heads =
            |p: Tensor<B, 3>, count: usize| p.reshape([n, t, count, head_dim]).swap_dims(1, 2);
        let q = rope.apply(heads(q, cfg.heads));
        let k = rope.apply_as(heads(k, kv_heads), kv_dtype);
        let v = heads(v, kv_heads);
        let v = match v.dtype() == kv_dtype {
            true => v,
            false => v.cast(kv_dtype),
        };
        [q, k, v]
    }

    /// The layer's output: `x` with attention's context `out` and then the MLP's added.
    fn finished(
        &self,
        index: usize,
        x: Tensor<B, 3>,
        out: Tensor<B, 4>,
        pass: &Pass<'_, B>,
    ) -> Tensor<B, 3> {
        let (cfg, operand, lora) = (pass.cfg, pass.operand, pass.lora(index));
        let [n, t, _] = x.dims();
        let stream = x.dtype();
        // Unfolded (a no-op unless the query heads were folded into rows).
        let out = out.reshape([n, cfg.heads, t, cfg.head_dim]);
        let context = pass.hooked(
            index,
            "attn_ctx",
            out.swap_dims(1, 2)
                .reshape([n, t, cfg.heads * cfg.head_dim]),
        );
        let read = lora.map(|_| context.clone());
        let y = project_into(context, &self.self_attn.o_proj, stream);
        let x = x + adapted(lora.and_then(|l| l.o_proj.as_ref()), read.as_ref(), y);

        let h = pass.hooked(
            index,
            "mlp_in",
            normed_as(&self.post_attention_layernorm, x.clone(), operand),
        );
        let m = &self.mlp;
        let read = lora.map(|_| h.clone());
        let [gate, up] = m.gate_and_up(h, |x, w| project_into(x, w, stream));
        let read = read.as_ref();
        let gate = adapted(lora.and_then(|l| l.gate_proj.as_ref()), read, gate);
        let up = adapted(lora.and_then(|l| l.up_proj.as_ref()), read, up);
        let hidden = match operand {
            // Rounded once where it is made (`burn_tt::silu_mul_as`): the F32 product then the cast,
            // bit for bit but under the performance contract, whose BF16 one has a shorter exponential.
            Some(dtype) if dtype != gate.dtype() => burn_tt::silu_mul_as(&gate, &up, dtype)
                .unwrap_or_else(|| (silu(gate) * up).cast(dtype)),
            // Under gradients one op, which keeps its two operands for them; without, the backend fuses the two.
            _ => match pass.adapters {
                Some(_) => burn_tt::silu_mul_as(&gate, &up, gate.dtype()),
                None => None,
            }
            .unwrap_or_else(|| silu(gate) * up),
        };
        let hidden = pass.hooked(index, "mlp_hidden", hidden);
        let read = lora.map(|_| hidden.clone());
        let y = project_into(hidden, &m.down_proj, stream);
        x + adapted(lora.and_then(|l| l.down_proj.as_ref()), read.as_ref(), y)
    }
}

fn causal(is_causal: bool) -> AttentionModuleOptions {
    AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal,
    }
}

/// What row `g t + i` of a key/value head's folded queries may not attend to: the positions after `i`
/// (`[1, 1, groups t, t]`, `true` where it may not).
pub(super) fn folded_causal_mask<B: Backend>(
    groups: usize,
    t: usize,
    device: &B::Device,
) -> Tensor<B, 4, Bool> {
    let later = (0..groups * t).flat_map(|row| (0..t).map(move |c| c > row % t));
    Tensor::from_data(
        TensorData::new(later.collect::<Vec<_>>(), [1, 1, groups * t, t]),
        device,
    )
}
