//! The shortcut/latent MoE of `kernel-specs.md` §7.7, plus the dense squared-ReLU FFN
//! (§7.5). Routed experts stay MXFP4-packed in the mmap'd checkpoint and are
//! dequantized only when routed to (§7.9 invariant: never materialized as F32).

use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::ops::{project, rms_norm, srelu};
use super::runtime::Runtime;
use super::weights::Checkpoint;

/// The router-weight denominator floor of the reference (`SUM_CLAMP` there): 2^-14.
#[allow(clippy::excessive_precision)]
const SUM_CLAMP: f32 = 6.103515625e-5;

/// Routed experts: either dense F32 (synthetic tests) or packed MXFP4 in the checkpoint.
#[derive(Debug, Clone)]
pub enum Experts<B: Backend> {
    Dense(Vec<(Tensor<B, 2>, Tensor<B, 2>)>),
    Packed { prefix: String },
}

impl<B: Backend> Experts<B> {
    /// Dequantize expert `e`: `(w1 [hidden, latent], w2 [latent, hidden])`.
    pub fn pair(
        &self,
        ckpt: Option<&Checkpoint>,
        e: usize,
        rt: &Runtime,
        device: &B::Device,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        match self {
            Experts::Dense(v) => (v[e].0.clone(), v[e].1.clone()),
            Experts::Packed { prefix } => {
                let ckpt = ckpt.expect("packed experts need the checkpoint");
                let w1 = ckpt
                    .mxfp4_dequant(
                        &format!("{prefix}experts.{e}.w1.weight"),
                        &format!("{prefix}experts.{e}.w1.weight_scale"),
                        rt.expert_hidden,
                        rt.expert_latent,
                    )
                    .expect("expert w1");
                let w2 = ckpt
                    .mxfp4_dequant(
                        &format!("{prefix}experts.{e}.w2.weight"),
                        &format!("{prefix}experts.{e}.w2.weight_scale"),
                        rt.expert_latent,
                        rt.expert_hidden,
                    )
                    .expect("expert w2");
                (Tensor::from_data(w1, device), Tensor::from_data(w2, device))
            }
        }
    }
}

/// One MoE block's weights.
#[derive(Debug, Clone)]
pub struct MoeW<B: Backend> {
    pub gate: Tensor<B, 2>,                      // [n_experts, dim] plain BF16
    pub router_biases: Tensor<B, 1>,             // [n_experts]
    pub down: Tensor<B, 2>,                      // [latent, dim] plain
    pub up: Tensor<B, 2>,                        // [dim, latent] plain
    pub norm: Tensor<B, 1>,                      // [latent]
    pub shared_w1: Tensor<B, 2>,                 // [hidden, dim] FP8-block
    pub shared_w2: Tensor<B, 2>,                 // [dim, hidden] FP8-block
    pub shortcut_reader: Option<Tensor<B, 1>>,   // [streams]
    pub shortcut_pre_norm: Option<Tensor<B, 1>>, // [dim]
    pub experts: Experts<B>,
}

impl<B: Backend> MoeW<B> {
    /// The routed path's input from the wide-residual streams (§7.7 Q9): the sigmoid mix
    /// (unnormalized), then the pre-norm. `streams: [streams, dim]`.
    pub fn shortcut_input(&self, rt: &Runtime, streams: &Tensor<B, 2>) -> Tensor<B, 2> {
        let reader = self.shortcut_reader.as_ref().expect("shortcut reader");
        let p = sigmoid(reader.clone()).unsqueeze_dim::<2>(1); // [streams, 1]
        let h = (streams.clone() * p).sum_dim(0); // [1, dim]
        rms_norm(
            h,
            self.shortcut_pre_norm.as_ref().expect("pre-norm"),
            rt.norm_eps,
        )
    }

    /// `forward_split`: routed experts read `routed`, the shared expert reads `shared`.
    /// Scores are `sigmoid(gate @ routed)`; selection is on `scores + router_biases`;
    /// the combine weights are the unbiased selected scores normalized by their sum
    /// (floored at `SUM_CLAMP`) times `routed_scale`.
    pub fn forward_split(
        &self,
        rt: &Runtime,
        ckpt: Option<&Checkpoint>,
        routed: &Tensor<B, 2>,
        shared: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let k = rt.experts_per_tok;
        let scores = sigmoid(project(routed.clone(), &self.gate)); // [1, n]
        let biased = scores.clone() + self.router_biases.clone().unsqueeze::<2>();
        let (_bv, ids) = biased.squeeze_dim::<1>(0).topk_with_indices(k, 0); // [k] Int
        let sel_scores = scores.clone().gather(1, ids.clone().unsqueeze_dim::<2>(0)); // [1, k]
        let denom = sel_scores
            .clone()
            .sum()
            .clamp_min(SUM_CLAMP)
            .unsqueeze::<2>(); // [1, 1]
        let weights = sel_scores / denom * rt.routed_scale; // [1, k]

        let xl = project(routed.clone(), &self.down); // [1, latent]
        let mut y = Tensor::zeros([1, rt.expert_latent], device);
        let ids_v: Vec<usize> = ids
            .into_data()
            .convert::<i64>()
            .to_vec::<i64>()
            .expect("int ids")
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let w_v: Vec<f32> = weights
            .squeeze_dim::<1>(0)
            .into_data()
            .to_vec::<f32>()
            .expect("weights")
            .into_iter()
            .collect();
        for (i, e) in ids_v.iter().enumerate() {
            if w_v[i] == 0.0 {
                continue; // the reference skips zero-weight experts
            }
            let (w1, w2) = self.experts.pair(ckpt, *e, rt, device);
            let h = srelu(project(xl.clone(), &w1), rt.srelu_clamp); // [1, hidden]
            let yk = project(h, &w2); // [1, latent]
            y = y + yk * w_v[i];
        }
        let yr = rms_norm(y, &self.norm, rt.norm_eps);
        let mut out = project(yr, &self.up); // [1, dim]
                                             // shared expert, ungated, on the FFN-stream input
        let hs = srelu(project(shared.clone(), &self.shared_w1), rt.srelu_clamp);
        let ys = project(hs, &self.shared_w2);
        out = out + ys;
        out
    }

    /// The MTP block's MoE: no shortcut, both paths read `x`.
    pub fn forward(
        &self,
        rt: &Runtime,
        ckpt: Option<&Checkpoint>,
        x: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        self.forward_split(rt, ckpt, x, x, device)
    }
}

/// The dense squared-ReLU FFN (`ffn.ffn.*`, FP8-block).
#[derive(Debug, Clone)]
pub struct DenseFfnW<B: Backend> {
    pub w1: Tensor<B, 2>, // [hidden, dim]
    pub w2: Tensor<B, 2>, // [dim, hidden]
}

impl<B: Backend> DenseFfnW<B> {
    pub fn forward(&self, rt: &Runtime, x: &Tensor<B, 2>) -> Tensor<B, 2> {
        let h = srelu(project(x.clone(), &self.w1), rt.srelu_clamp);
        project(h, &self.w2)
    }
}

/// Load a MoE block. `prefix` is `layers.N.` or `mtp_layers.0.`; `with_shortcut` is true
/// for decoder slots (the MTP block has no shortcut reader).
pub fn load_moe<B: Backend>(
    ckpt: &Checkpoint,
    prefix: &str,
    with_shortcut: bool,
    device: &B::Device,
) -> Result<MoeW<B>, super::CheckpointError> {
    let f = |name: &str| {
        Ok(Tensor::<B, 2>::from_data(
            ckpt.tensor_f32(&format!("{prefix}{name}"))?,
            device,
        ))
    };
    let f1 = |name: &str| {
        let d = ckpt.tensor_f32(&format!("{prefix}{name}"))?;
        let n = d.shape.dims::<1>()[0];
        Ok(Tensor::<B, 1>::from_data(d, device).reshape([n]))
    };
    let fp8 = |name: &str| {
        Ok(Tensor::<B, 2>::from_data(
            ckpt.fp8_dequant(
                &format!("{prefix}{name}.weight"),
                &format!("{prefix}{name}.qscale_weight"),
            )?,
            device,
        ))
    };
    Ok(MoeW {
        gate: f("gate.weight")?,
        router_biases: f1("router_biases")?,
        down: f("routed_expert_down_proj.weight")?,
        up: f("routed_expert_up_proj.weight")?,
        norm: f1("routed_expert_norm.weight")?,
        shared_w1: fp8("shared_experts.w1")?,
        shared_w2: fp8("shared_experts.w2")?,
        shortcut_reader: if with_shortcut {
            Some(f1("shortcut_moe_reader.read_logit")?)
        } else {
            None
        },
        shortcut_pre_norm: if with_shortcut {
            Some(f1("shortcut_moe_pre_norm.weight")?)
        } else {
            None
        },
        experts: Experts::Packed {
            prefix: prefix.to_owned(),
        },
    })
}

/// Load a dense FFN slot.
pub fn load_dense_ffn<B: Backend>(
    ckpt: &Checkpoint,
    layer: usize,
    device: &B::Device,
) -> Result<DenseFfnW<B>, super::CheckpointError> {
    let p = format!("layers.{layer}.ffn.ffn.");
    Ok(DenseFfnW {
        w1: Tensor::from_data(
            ckpt.fp8_dequant(&format!("{p}w1.weight"), &format!("{p}w1.qscale_weight"))?,
            device,
        ),
        w2: Tensor::from_data(
            ckpt.fp8_dequant(&format!("{p}w2.weight"), &format!("{p}w2.qscale_weight"))?,
            device,
        ),
    })
}

/// A synthetic MoE block for tests.
pub fn random_moe<B: Backend>(rt: &Runtime, with_shortcut: bool, device: &B::Device) -> MoeW<B> {
    use burn::tensor::Distribution;
    let n = Distribution::Normal(0.0, 0.02_f64);
    let r = |shape: [usize; 2]| Tensor::<B, 2>::random(shape, n, device);
    let r1 = |d: usize| Tensor::<B, 1>::random([d], n, device);
    MoeW {
        gate: r([rt.n_experts, rt.dim]),
        router_biases: r1(rt.n_experts),
        down: r([rt.expert_latent, rt.dim]),
        up: r([rt.dim, rt.expert_latent]),
        norm: r1(rt.expert_latent),
        shared_w1: r([rt.expert_hidden, rt.dim]),
        shared_w2: r([rt.dim, rt.expert_hidden]),
        shortcut_reader: if with_shortcut {
            Some(r1(rt.wide_streams))
        } else {
            None
        },
        shortcut_pre_norm: if with_shortcut {
            Some(r1(rt.dim))
        } else {
            None
        },
        experts: random_experts(rt, device),
    }
}

/// Synthetic experts for tests.
pub fn random_experts<B: Backend>(rt: &Runtime, device: &B::Device) -> Experts<B> {
    use burn::tensor::Distribution;
    Experts::Dense(
        (0..rt.n_experts)
            .map(|_| {
                (
                    Tensor::<B, 2>::random(
                        [rt.expert_hidden, rt.expert_latent],
                        Distribution::Normal(0.0, 0.02_f64),
                        device,
                    ),
                    Tensor::<B, 2>::random(
                        [rt.expert_latent, rt.expert_hidden],
                        Distribution::Normal(0.0, 0.02_f64),
                        device,
                    ),
                )
            })
            .collect(),
    )
}
