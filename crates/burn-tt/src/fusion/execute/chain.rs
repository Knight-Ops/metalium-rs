//! Running a chain: the op it composes, or its operations.

use burn_backend::ops::{ActivationOps, FloatTensorOps};
use burn_backend::TensorMetadata;

use super::Run;
use crate::fusion::chain::{ChainKind, ChainMatch};
use crate::fusion::count;
use crate::server::note;
use crate::{TtBackend, TtTensor};

/// `op` under `kind`'s name in the report.
fn named<R>(kind: ChainKind, op: impl FnOnce() -> R) -> R {
    let _op = crate::report::enter(kind.name(), true);
    op()
}

impl Run<'_> {
    /// Runs `m` as the operation it composes, on `TtBackend`, where its scalars are the pattern's and
    /// the operation applies; else its operations.
    pub(in crate::fusion) fn chain(&mut self, m: &ChainMatch) {
        let bound = m.bind(|id| self.scalar(id));
        let Some(bound) = bound.filter(|bound| self.chain_applies(m, bound)) else {
            return self.as_recorded(0..m.num_ops);
        };
        // A number that moves from step to step of a traced training step is read by an op of its own.
        let numbers: Vec<u32> = bound.iter().map(|&v| (v as f32).to_bits()).collect();
        if note::apart(&numbers).contains(&true) {
            return self.as_recorded(0..m.num_ops);
        }
        self.as_recorded(0..m.lead);
        // What the operations before the chain may make is looked at from here.
        let made = match m.kind {
            ChainKind::PickNormalize => self.pick_normalize(m, &bound),
            ChainKind::Softmax if !self.softmax_applies(m) => None,
            kind => {
                count(kind.name());
                let inputs: Vec<TtTensor> = m.inputs.iter().map(|t| self.float(t)).collect();
                Some(composed(kind, &inputs, &bound))
            }
        };
        let Some(made) = made else {
            return self.as_recorded(m.lead..m.num_ops);
        };
        let out = self.global(&m.out);
        self.register(&out, made);
        self.drops(&m.drops);
    }

    /// Whether a chain whose scalars held runs as its op: an L2 clip only where its comparison's and
    /// its fill's bounds are one value and the fused factor applies to its input; one with a knob,
    /// where that is on (a plan explored with it on may run after it is turned off).
    fn chain_applies(&mut self, m: &ChainMatch, bound: &[f64]) -> bool {
        match m.kind {
            ChainKind::L2Clip => {
                let (cap, fill) = (bound[2], bound[3]);
                let x = self.peek(&m.inputs[0]);
                cap.to_bits() == fill.to_bits()
                    && crate::ops::float::l2_clip_applies(&x, cap as f32)
            }
            ChainKind::Softmax => crate::switches::softmax_short(),
            ChainKind::PickNormalize => crate::switches::pick_normalize(),
            ChainKind::SumProducts => crate::switches::route_joined(),
            _ => true,
        }
    }

    /// Whether the row takes the one op.
    fn softmax_applies(&mut self, m: &ChainMatch) -> bool {
        crate::ops::activation::softmax_short_applies(&self.peek(&m.inputs[0]))
    }

    /// A router's weights from its picks, whose indices are integers: its inputs looked at first, and
    /// taken only if the one op runs.
    fn pick_normalize(&mut self, m: &ChainMatch, bound: &[f64]) -> Option<TtTensor> {
        let (x, ids) = (self.peek(&m.inputs[0]), self.peek_int(&m.inputs[1]));
        // Converted as `float_add_scalar` and `float_mul_scalar` convert them.
        let scalar = |k: usize| bound.get(k).map(|&v| v as f32);
        let made = named(m.kind, || {
            crate::ops::pick_normalize_native(&x, &ids, scalar(0), scalar(1))
        })?;
        count(m.kind.name());
        // Taken as the stream would take them (a last read frees its handle).
        let _ = self.float(&m.inputs[0]);
        let _ = self.int(&m.inputs[1]);
        Some(made)
    }
}

/// What a chain of `kind` computes from `inputs` and the values of its bound scalars
/// ([`ChainMatch::bind`]): one op where the separate ops would be SFPU ops on plain F32 (the same
/// instructions, so the same bits) and the op takes them, else those ops.
fn composed(kind: ChainKind, inputs: &[TtTensor], bound: &[f64]) -> TtTensor {
    let x = &inputs[0];
    match kind {
        // The generated dispatch: BF16 and block-float inputs widen and round exactly as
        // Burn's composition's casts do.
        ChainKind::Sigmoid => TtBackend::sigmoid(x.clone()),
        ChainKind::Silu | ChainKind::SiluMul => silu_mul(kind, x, inputs.get(1)),
        ChainKind::MulAdd => {
            let first = TtBackend::float_mul(x.clone(), inputs[1].clone());
            let (c, d) = (&inputs[2], &inputs[3]);
            let fused = named(kind, || crate::ops::float::float_mul_add(c, d, &first));
            fused.unwrap_or_else(|| {
                TtBackend::float_add(first, TtBackend::float_mul(c.clone(), d.clone()))
            })
        }
        // The factor in one op, then the product.
        ChainKind::L2Clip => {
            let [eps, scale, cap] = [bound[0], bound[1], bound[2]].map(|v| v as f32);
            named(kind, || {
                crate::ops::float::float_l2_clip(x, eps, scale, cap)
            })
            .expect("checked by `chain_applies`")
        }
        // One op, bit for bit the five, or the six with the scale (a bound scalar, converted as
        // `float_mul_scalar` converts it).
        ChainKind::Softmax => {
            let scale = bound.first().map(|&v| v as f32);
            named(kind, || {
                crate::ops::activation::softmax_short_last(x, scale)
            })
            .expect("checked by `softmax_applies`")
        }
        ChainKind::PickNormalize => unreachable!("run by `pick_normalize`"),
        ChainKind::SumProducts => {
            let w = &inputs[1];
            named(kind, || crate::ops::sum_products_native(x, w)).unwrap_or_else(|| {
                TtBackend::float_sum_dim(TtBackend::float_mul(x.clone(), w.clone()), 0)
            })
        }
        ChainKind::RmsNorm => rms_norm(x, bound[0]),
    }
}

/// `silu(x)`, or `silu(x) * y`.
fn silu_mul(kind: ChainKind, x: &TtTensor, y: Option<&TtTensor>) -> TtTensor {
    let fused = named(kind, || crate::ops::float::float_silu_mul(x, y));
    fused.unwrap_or_else(|| {
        let s = TtBackend::sigmoid(x.clone());
        let t = TtBackend::float_mul(x.clone(), s);
        match y {
            Some(y) => TtBackend::float_mul(t, y.clone()),
            None => t,
        }
    })
}

/// `x / sqrt(mean(x x) + eps)` over the last dimension, `eps` converted as `float_add_scalar`
/// converts it: one kernel where the row fits a job.
fn rms_norm(x: &TtTensor, eps: f64) -> TtTensor {
    let kind = ChainKind::RmsNorm;
    let fused = named(kind, || crate::ops::float::float_rms_norm(x, eps as f32));
    fused.unwrap_or_else(|| {
        let last = x.shape().num_dims() - 1;
        let squares = TtBackend::float_mul(x.clone(), x.clone());
        let mean = TtBackend::float_mean_dim(squares, last);
        let shifted = TtBackend::float_add_scalar(mean, eps.into());
        let rms = TtBackend::float_sqrt(shifted);
        TtBackend::float_div(x.clone(), rms)
    })
}
