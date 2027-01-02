//! Attention with a gradient of its own.
//!
//! Burn's `Autodiff` composes attention from tracked operations: every score tensor of every layer is kept from the
//! forward pass to the backward one, and the softmax's maximum finds its index as well. [`attention`] keeps the
//! queries, keys and values alone and computes the probabilities again when their gradients are wanted.

use burn_backend::ops::AttentionModuleOptions;
use burn_backend::tensor::{BoolTensor, FloatTensor};
use burn_backend::{Backend, DType};
use burn_tensor::{module, Bool, Tensor};

use super::card_op::cast;
use super::differentiated::{differentiated, primitive, tensor, Differentiated, Made};
use super::rounded::to;

/// Burn's attention of `[batch, heads, _, _]` operands (`burn::tensor::module::attention`), bit for bit, on any
/// backend. On `Autodiff` over one of the card's backends its backward pass is one op's, which holds no tensor of
/// the scores' size between the two passes. A softcap and operands whose batches or heads are broadcast keep Burn's.
pub fn attention<B: Backend>(
    query: Tensor<B, 4>,
    key: Tensor<B, 4>,
    value: Tensor<B, 4>,
    mask: Option<Tensor<B, 4, Bool>>,
    options: AttentionModuleOptions,
) -> Tensor<B, 4> {
    let of = [&query, &key, &value];
    let heads = of.map(|t| [t.dims()[0], t.dims()[1]]);
    if options.softcap.is_none() && heads[0] == heads[1] && heads[0] == heads[2] {
        let op = Attention {
            mask: mask.clone().map(Tensor::into_primitive),
            options,
            of: of.map(Tensor::dtype),
        };
        let inputs = of.map(|t| primitive(t.clone()));
        if let Some(out) = differentiated::<B, 3>(&op, inputs) {
            return tensor(out);
        }
    }
    module::attention(query, key, value, mask, None, options)
}

/// [`attention`]'s op: `mask` is the boolean primitive of the backend below `Autodiff`, `of` the operands' dtypes.
#[derive(Clone, Debug)]
struct Attention<M> {
    mask: Option<M>,
    options: AttentionModuleOptions,
    of: [DType; 3],
}

impl<M: Clone + std::fmt::Debug + Send + 'static> Attention<M> {
    fn mask<B: Backend>(&self) -> Option<Tensor<B, 4, Bool>> {
        self.mask.clone().map(|m| {
            let m = cast::<M, BoolTensor<B>>(m).expect("`Autodiff` has its inner backend's masks");
            Tensor::from_primitive(m)
        })
    }

    fn scale(&self, head_dim: usize) -> f64 {
        let usual = || 1.0 / (head_dim as f64).sqrt();
        self.options.scale.unwrap_or_else(usual)
    }

    /// The probabilities the forward pass computed, in F32: a row whose positions are all masked is zeros.
    fn probabilities<B: Backend>(&self, q: Tensor<B, 4>, k: Tensor<B, 4>) -> Tensor<B, 4> {
        let ([_, _, rows, d], cols) = (q.dims(), k.dims()[2]);
        let device = q.device();
        let mut scores = q.matmul(k.transpose()).mul_scalar(self.scale(d));
        let causal = self.options.is_causal.then(|| {
            let later =
                Tensor::<B, 2, Bool>::tril_mask([rows, cols], cols as i64 - rows as i64, &device);
            later.unsqueeze::<4>()
        });
        for mask in [self.mask::<B>(), causal].into_iter().flatten() {
            let mask = mask.expand(scores.dims());
            scores = scores.mask_fill(mask, f32::NEG_INFINITY);
        }
        let max = scores.clone().max_dim(3).clamp_min(f32::MIN);
        let exp = (scores - max).exp();
        let sum = exp.clone().sum_dim(3).clamp_min(f32::MIN_POSITIVE);
        exp / sum
    }
}

impl<M: Clone + std::fmt::Debug + Send + 'static> Differentiated<3> for Attention<M> {
    fn forward<B: Backend>(&self, inputs: [FloatTensor<B>; 3]) -> Option<Made<B>> {
        let [q, k, v] = inputs.map(tensor::<B, 4>);
        let options = self.options;
        Some(Made::of(primitive(module::attention(
            q,
            k,
            v,
            self.mask::<B>(),
            None,
            options,
        ))))
    }

    fn reads(&self, [q, k, _]: [bool; 3]) -> [bool; 3] {
        // Every gradient is made of the probabilities; those of the scores' operands read the values too.
        [true, true, q || k]
    }

    /// With `P` the probabilities and `g` the result's gradient, `V`'s is `P^T g`; the scores' is
    /// `P (g V^T - rowsum(P g V^T))`, whose products with `K` and `Q` are the other two.
    fn backward<B: Backend>(
        &self,
        inputs: [Option<FloatTensor<B>>; 3],
        _kept: Vec<FloatTensor<B>>,
        grad: FloatTensor<B>,
        [dq, dk, dv]: [bool; 3],
    ) -> [Option<FloatTensor<B>>; 3] {
        let wide = |t: FloatTensor<B>| to(tensor::<B, 4>(t), DType::F32);
        let [Some(q), Some(k), v] = inputs.map(|t| t.map(wide)) else {
            unreachable!("the queries and keys are kept");
        };
        let g = wide(grad);
        let p = self.probabilities(q.clone(), k.clone());
        let of_v = dv.then(|| p.clone().transpose().matmul(g.clone()));
        let of_scores = v.map(|v| {
            let along = g.matmul(v.transpose());
            let mean = (p.clone() * along.clone()).sum_dim(3);
            (p * (along - mean)).mul_scalar(self.scale(q.dims()[3]))
        });
        let of = |wanted: bool, made: &dyn Fn(Tensor<B, 4>) -> Tensor<B, 4>| {
            of_scores.clone().filter(|_| wanted).map(made)
        };
        let of_q = of(dq, &|s| s.matmul(k.clone()));
        let of_k = of(dk, &|s| s.transpose().matmul(q.clone()));
        let [tq, tk, tv] = self.of;
        [(of_q, tq), (of_k, tk), (of_v, tv)].map(|(t, dtype)| t.map(|t| primitive(to(t, dtype))))
    }
}
