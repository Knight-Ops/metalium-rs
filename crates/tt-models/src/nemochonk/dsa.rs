//! DSA (sparse) attention and its indexer, `kernel-specs.md` §7.3 and §4: query
//! heads of `head_dim` over `n_kv_heads` KV heads, no RoPE (`nope`), softmax
//! restricted to the indexer-selected keys. The indexer scores keys by
//! `sum_h w_h * relu(q_h . k_j)` with `w_h = (weights_proj[h] . x) / sqrt(head_dim * heads)`.

use burn::tensor::activation::softmax;
use burn::tensor::backend::Backend;
use burn::tensor::{s, Int, Tensor};

use super::ops::{layer_norm, project};
use super::runtime::Runtime;

/// DSA attention projections, F32 `[out, in]`, dequantized from FP8-block at load.
#[derive(Debug, Clone)]
pub struct AttnW<B: Backend> {
    pub wq: Tensor<B, 2>, // [n_heads * head_dim, dim]
    pub wk: Tensor<B, 2>, // [n_kv_heads * head_dim, dim]
    pub wv: Tensor<B, 2>, // [n_kv_heads * head_dim, dim]
    pub wo: Tensor<B, 2>, // [dim, n_heads * head_dim]
}

/// The DSA indexer: `wq_b` is FP8-block, `wk`/`weights_proj` plain BF16, the norms biased.
#[derive(Debug, Clone)]
pub struct IndexerW<B: Backend> {
    pub wq_b: Tensor<B, 2>,         // [dsa_heads * dsa_head_dim, dim]
    pub wk: Tensor<B, 2>,           // [dsa_head_dim, dim]
    pub weights_proj: Tensor<B, 2>, // [dsa_heads, dim]
    pub q_norm: Tensor<B, 1>,       // [dim]
    pub q_norm_bias: Tensor<B, 1>,  // [dim]
    pub k_norm: Tensor<B, 1>,       // [dsa_head_dim]
    pub k_norm_bias: Tensor<B, 1>,  // [dsa_head_dim]
}

/// KV cache of one attention slot: `[positions, 2 * kv_dim]` rows `[K | V]`, F32 (§7.9).
#[derive(Debug, Clone)]
pub struct AttnState<B: Backend> {
    pub kv: Tensor<B, 2>,
}

/// Indexer key cache: `[positions, dsa_head_dim]`.
#[derive(Debug, Clone)]
pub struct IndexerState<B: Backend> {
    pub keys: Tensor<B, 2>,
}

impl<B: Backend> AttnState<B> {
    pub fn new(rt: &Runtime, device: &B::Device) -> Self {
        Self {
            kv: Tensor::zeros([0, 2 * rt.n_kv_heads * rt.head_dim], device),
        }
    }
    /// Rows written so far.
    pub fn len(&self) -> usize {
        self.kv.dims()[0]
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Drop every row after `pos` (speculative rewind).
    pub fn truncate(&mut self, pos: usize, kv_dim: usize) {
        self.kv = self.kv.clone().slice([0..pos, 0..2 * kv_dim]);
    }
}

impl<B: Backend> IndexerState<B> {
    pub fn new(rt: &Runtime, device: &B::Device) -> Self {
        Self {
            keys: Tensor::zeros([0, rt.dsa_head_dim], device),
        }
    }
    /// Drop every key after `pos` (speculative rewind).
    pub fn truncate(&mut self, pos: usize, head_dim: usize) {
        self.keys = self.keys.clone().slice([0..pos, 0..head_dim]);
    }
}

impl<B: Backend> AttnW<B> {
    /// One token at `pos`. `x: [1, dim]`; `sel`: the selected key positions, or `None`
    /// for dense causal (every `0..=pos`).
    pub fn forward(
        &self,
        rt: &Runtime,
        x: &Tensor<B, 2>,
        st: &mut AttnState<B>,
        pos: usize,
        sel: Option<&Tensor<B, 1, Int>>,
    ) -> Tensor<B, 2> {
        let hd = rt.head_dim;
        let nh = rt.n_heads;
        let nkv = rt.n_kv_heads;
        let kv_dim = nkv * hd;
        let q = project(x.clone(), &self.wq); // [1, nh*hd]
        let k = project(x.clone(), &self.wk); // [1, kv_dim]
        let v = project(x.clone(), &self.wv);
        let kv_row = Tensor::cat(vec![k, v], 1); // [1, 2*kv_dim]
        st.kv = Tensor::cat(vec![st.kv.clone(), kv_row], 0); // [pos+1, 2*kv_dim]

        let all_k = st.kv.clone().slice([0..pos + 1, 0..kv_dim]); // [pos+1, kv_dim]
        let all_v = st.kv.clone().slice([0..pos + 1, kv_dim..2 * kv_dim]);
        // Gather the selected rows when a selection is given.
        let (ks, vs) = match sel {
            Some(sel) => {
                let idx = sel.clone().unsqueeze_dim::<2>(1).repeat_dim(1, kv_dim); // [count, kv_dim]
                (all_k.gather(0, idx.clone()), all_v.gather(0, idx))
            }
            None => (all_k, all_v),
        };

        let scale = (hd as f32).sqrt().recip();
        let group = nh / nkv;
        let device = x.device();
        let mut ctx = Tensor::zeros([1, nh * hd], &device);
        for h in 0..nh {
            let kvh = h / group;
            let qh = q.clone().slice([0..1, h * hd..(h + 1) * hd]); // [1, hd]
            let ksh = ks.clone().slice(s![.., kvh * hd..(kvh + 1) * hd]); // [count, hd]
            let scores = ksh.matmul(qh.transpose()) * scale; // [count, 1]
            let p = softmax(scores, 0); // [count, 1]
            let vh = vs.clone().slice(s![.., kvh * hd..(kvh + 1) * hd]); // [count, hd]
            let c = p.transpose().matmul(vh); // [1, hd]
            ctx = ctx.slice_assign([0..1, h * hd..(h + 1) * hd], c);
        }
        project(ctx, &self.wo)
    }
}

impl<B: Backend> IndexerW<B> {
    /// The indexer key of one token from the (mixer-normed) input: LayerNorm(wk @ x).
    pub fn key(&self, rt: &Runtime, x: &Tensor<B, 2>) -> Tensor<B, 1> {
        let raw = project(x.clone(), &self.wk); // [1, dsa_head_dim]
        layer_norm(raw, &self.k_norm, &self.k_norm_bias, rt.dsa_eps).squeeze_dim::<1>(0)
    }

    /// Append the current token's key to `keys` and select the `min(topk, pos+1)`
    /// best positions. The score is `sum_h w_h * relu(q_h . k_j)`; burn's topk is
    /// deterministic, and both the main path and the MTP draft call this same
    /// function, so a selection is consistent across the two.
    pub fn select(
        &self,
        rt: &Runtime,
        x: &Tensor<B, 2>,
        keys: &Tensor<B, 2>,
        pos: usize,
    ) -> Tensor<B, 1, Int> {
        let h = rt.dsa_heads;
        let n = rt.dsa_head_dim;
        let xn = layer_norm(x.clone(), &self.q_norm, &self.q_norm_bias, rt.dsa_eps); // [1, dim]
        let q = project(xn, &self.wq_b).reshape([h, n]); // [h, n]
                                                         // w[h] = (weights_proj[h] . x) / sqrt(head_dim * heads), from the un-layer-normed x
        let wts = project(x.clone(), &self.weights_proj) * ((n * h) as f32).sqrt().recip(); // [1, h]
        let d = q.matmul(keys.clone().transpose()); // [h, pos+1]
        let score = wts.matmul(d.clamp_min(0.0)); // [1, pos+1]: score[j] = sum_h wts[h] * relu(q_h . k_j)
        let count = rt.dsa_topk.min(pos + 1);
        let (_vals, idx) = score.squeeze_dim::<1>(0).topk_with_indices(count, 0);
        idx
    }
}

/// A synthetic attention for tests.
pub fn random_attn<B: Backend>(rt: &Runtime, device: &B::Device) -> AttnW<B> {
    use burn::tensor::Distribution;
    let n = Distribution::Normal(0.0, 0.02_f64);
    AttnW {
        wq: Tensor::random([rt.n_heads * rt.head_dim, rt.dim], n, device),
        wk: Tensor::random([rt.n_kv_heads * rt.head_dim, rt.dim], n, device),
        wv: Tensor::random([rt.n_kv_heads * rt.head_dim, rt.dim], n, device),
        wo: Tensor::random([rt.dim, rt.n_heads * rt.head_dim], n, device),
    }
}

/// A synthetic indexer for tests.
pub fn random_indexer<B: Backend>(rt: &Runtime, device: &B::Device) -> IndexerW<B> {
    use burn::tensor::Distribution;
    let n = Distribution::Normal(0.0, 0.02_f64);
    IndexerW {
        wq_b: Tensor::random([rt.dsa_heads * rt.dsa_head_dim, rt.dim], n, device),
        wk: Tensor::random([rt.dsa_head_dim, rt.dim], n, device),
        weights_proj: Tensor::random([rt.dsa_heads, rt.dim], n, device),
        q_norm: Tensor::random([rt.dim], n, device),
        q_norm_bias: Tensor::random([rt.dim], n, device),
        k_norm: Tensor::random([rt.dsa_head_dim], n, device),
        k_norm_bias: Tensor::random([rt.dsa_head_dim], n, device),
    }
}

/// Load the DSA attention (FP8-block projections) and indexer from the checkpoint
/// at tensor slot `layer` (`layers.{layer}.` prefix) — pass the `mtp_layers.0.`
/// prefix for the MTP block.
pub fn load_attn<B: Backend>(
    ckpt: &super::weights::Checkpoint,
    prefix: &str,
    device: &B::Device,
) -> Result<(AttnW<B>, IndexerW<B>), super::CheckpointError> {
    let p = format!("{prefix}attention.");
    let fp8 = |name: &str| -> Result<Tensor<B, 2>, super::CheckpointError> {
        let d = ckpt.fp8_dequant(
            &format!("{p}{name}.weight"),
            &format!("{p}{name}.qscale_weight"),
        )?;
        Ok(Tensor::from_data(d, device))
    };
    let plain = |name: &str| -> Result<Tensor<B, 2>, super::CheckpointError> {
        Ok(Tensor::from_data(
            ckpt.tensor_f32(&format!("{p}{name}"))?,
            device,
        ))
    };
    let f1 = |name: &str| -> Result<Tensor<B, 1>, super::CheckpointError> {
        let d = ckpt.tensor_f32(&format!("{p}{name}"))?;
        let n = d.shape.dims::<1>()[0];
        Ok(Tensor::<B, 1>::from_data(d, device).reshape([n]))
    };
    let iw = IndexerW {
        wq_b: fp8("indexer.wq_b")?,
        wk: plain("indexer.wk.weight")?,
        weights_proj: plain("indexer.weights_proj.weight")?,
        q_norm: f1("indexer.q_input_norm.weight")?,
        q_norm_bias: f1("indexer.q_input_norm.bias")?,
        k_norm: f1("indexer.k_norm.weight")?,
        k_norm_bias: f1("indexer.k_norm.bias")?,
    };
    Ok((
        AttnW {
            wq: fp8("wq")?,
            wk: fp8("wk")?,
            wv: fp8("wv")?,
            wo: fp8("wo")?,
        },
        iw,
    ))
}
