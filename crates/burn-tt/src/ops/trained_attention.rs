//! Attention with a gradient of its own.
//!
//! Burn's `Autodiff` composes attention from tracked operations: every score tensor of every layer is kept from the
//! forward pass to the backward one, and the softmax's maximum finds its index as well. [`attention`] keeps the
//! queries, keys and values alone and computes the probabilities again when their gradients are wanted.

use burn_backend::ops::AttentionModuleOptions;
use burn_backend::tensor::{BoolTensor, FloatTensor};
use burn_backend::{Backend, DType};
use burn_tensor::{module, Bool, Tensor};

use super::card_op::{
    boolean, burn_bool, burn_float, card_op_or, cast, device_float, float, Operand,
};
use super::differentiated::{differentiated, primitive, tensor, Differentiated, Made};
use super::module::{self as card, Hidden};
use super::rounded::to;
use crate::TtBackend;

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

    /// The parts of the backward pass, on one op of the card's where there is one.
    fn parts<B: Backend>(&self, [q, k, v, g]: [Tensor<B, 4>; 4]) -> Parts<B> {
        let ([b, h, t, d], l) = (q.dims(), k.dims()[2]);
        let (causal, scale) = (self.options.is_causal, self.scale(d));
        let mask = self.mask::<B>();
        let given = || [q.clone(), k.clone(), v.clone(), g.clone()].map(float);
        let one_op = || {
            // One mask or the other: the op takes one.
            if causal == mask.is_some() {
                return None;
            }
            let [q, k, v, g] = given();
            let mut inputs = vec![q?, k?, v?, g?];
            inputs.extend(mask.clone().map(boolean));
            let scores: &[usize] = &[b, h, t, l];
            card_op_or(
                "burn-tt:attention_gradient",
                inputs,
                [scores, scores, &[b, h, t, d]].map(|dims| (dims, DType::F32)),
                move |x| {
                    let [q, k, v, g, mask @ ..] = &x[..] else {
                        unreachable!("four operands, and the mask if there is one")
                    };
                    let hidden = mask.first().map_or(Hidden::Later, Hidden::Where);
                    let _op = crate::report::enter("attention/gradient", true);
                    let made = card::attention_gradient([q, k, v, g], hidden, scale)?;
                    crate::report::made(true);
                    Some(made)
                },
                move |x| {
                    let mut x = x.into_iter();
                    let mut next = || x.next().expect("four operands");
                    let of = std::array::from_fn(|_| burn_float(next()));
                    let mask = x.next().map(burn_bool);
                    let Parts { p, s, of_q } = composed::<TtBackend>(of, mask, causal, scale);
                    [p, s, of_q].map(device_float)
                },
            )
        };
        if let Some(made) = one_op() {
            let [p, s, of_q] = made.map(Operand::float);
            return Parts { p, s, of_q };
        }
        composed([q, k, v, g], mask, causal, scale)
    }
}

/// What [`Attention`]'s gradients are made of: the probabilities `P`, the scores' gradient `S` and the queries' `S K`.
struct Parts<B: Backend> {
    p: Tensor<B, 4>,
    s: Tensor<B, 4>,
    of_q: Tensor<B, 4>,
}

/// [`Parts`] in Burn's operations.
fn composed<B: Backend>(
    [q, k, v, g]: [Tensor<B, 4>; 4],
    mask: Option<Tensor<B, 4, Bool>>,
    causal: bool,
    scale: f64,
) -> Parts<B> {
    let p = probabilities(q, k.clone(), mask, causal, scale);
    let along = g.matmul(v.transpose());
    let mean = (p.clone() * along.clone()).sum_dim(3);
    let s = (p.clone() * (along - mean)).mul_scalar(scale);
    let of_q = s.clone().matmul(k);
    Parts { p, s, of_q }
}

/// The probabilities the forward pass computed, in F32: a row whose positions are all masked is zeros.
fn probabilities<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    mask: Option<Tensor<B, 4, Bool>>,
    causal: bool,
    scale: f64,
) -> Tensor<B, 4> {
    let (rows, cols) = (q.dims()[2], k.dims()[2]);
    let device = q.device();
    let mut scores = q.matmul(k.transpose()).mul_scalar(scale);
    let causal = causal.then(|| {
        let later =
            Tensor::<B, 2, Bool>::tril_mask([rows, cols], cols as i64 - rows as i64, &device);
        later.unsqueeze::<4>()
    });
    for mask in [mask, causal].into_iter().flatten() {
        let mask = mask.expand(scores.dims());
        scores = scores.mask_fill(mask, f32::NEG_INFINITY);
    }
    let max = scores.clone().max_dim(3).clamp_min(f32::MIN);
    let exp = (scores - max).exp();
    let sum = exp.clone().sum_dim(3).clamp_min(f32::MIN_POSITIVE);
    exp / sum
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
        let by = |x: Tensor<B, 4>, y: Tensor<B, 4>| Some(x.transpose().matmul(y));
        let [of_q, of_k, of_v] = match v {
            Some(v) => {
                let Parts { p, s, of_q } = self.parts([q.clone(), k, v, g.clone()]);
                let of_v = dv.then(|| by(p, g)).flatten();
                [Some(of_q), dk.then(|| by(s, q)).flatten(), of_v]
            }
            None => {
                let scale = self.scale(q.dims()[3]);
                let p = probabilities(q, k, self.mask(), self.options.is_causal, scale);
                [None, None, by(p, g)]
            }
        };
        let of_q = of_q.filter(|_| dq);
        let [tq, tk, tv] = self.of;
        [(of_q, tq), (of_k, tk), (of_v, tv)].map(|(t, dtype)| t.map(|t| primitive(to(t, dtype))))
    }
}
