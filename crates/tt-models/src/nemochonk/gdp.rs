//! The GDP (gated delta-product) mixer, `kernel-specs.md` §7.4: three projections,
//! a causal depthwise conv (kernel 4) with SiLU per stream, then per value head a
//! decay and `num_householder` Householder delta-rule steps, and the gated,
//! per-head-normalized output projection.
//!
//! State: the conv history (oldest first, `kernel - 1` raw inputs per stream) and the
//! recurrent state `S: [v_heads * v_dim, qk_dim]`, one row per `(value head, value index)`.

use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::{s, Tensor};

use super::ops::{l2_normalize, project, softplus};
use super::runtime::Runtime;

/// The GDP mixer's weights, all F32 `[out, in]` as the checkpoint stores them.
/// The GDP projections carry no `qscale_weight`: they are plain BF16 in the file.
#[derive(Debug, Clone)]
pub struct GdpW<B: Backend> {
    pub wq: Tensor<B, 2>,      // [dim, dim]
    pub wk: Tensor<B, 2>,      // [householder * qk_heads * qk_dim, dim]
    pub wv: Tensor<B, 2>,      // [householder * v_heads * v_dim, dim]
    pub conv_q: Tensor<B, 2>,  // [dim, kernel]
    pub conv_k: Tensor<B, 2>,  // [k_width, kernel]
    pub conv_v: Tensor<B, 2>,  // [v_width, kernel]
    pub w_decay: Tensor<B, 2>, // [v_heads, dim]
    pub a_log: Tensor<B, 1>,   // [v_heads]
    pub dt_bias: Tensor<B, 1>, // [v_heads]
    pub w_beta: Tensor<B, 2>,  // [householder * v_heads, dim]
    pub o_norm: Tensor<B, 1>,  // [v_heads * v_dim]
    pub wo_gate: Tensor<B, 2>, // [v_heads * v_dim, dim]
    pub wo: Tensor<B, 2>,      // [dim, v_heads * v_dim]
}

/// The recurrence state of one GDP slot.
#[derive(Debug, Clone)]
pub struct GdpState<B: Backend> {
    /// Conv history, oldest first, one tensor per stream: `[kernel - 1, width]`.
    pub hist_q: Tensor<B, 2>, // [kernel - 1, dim]
    pub hist_k: Tensor<B, 2>, // [kernel - 1, k_width]
    pub hist_v: Tensor<B, 2>, // [kernel - 1, v_width]
    /// `S: [v_heads * v_dim, qk_dim]`.
    pub s: Tensor<B, 2>,
}

impl<B: Backend> GdpState<B> {
    pub fn new(rt: &Runtime, device: &B::Device) -> Self {
        let k = rt.gdp_conv - 1;
        Self {
            hist_q: Tensor::zeros([k, rt.dim], device),
            hist_k: Tensor::zeros([k, rt.gdp_k_width()], device),
            hist_v: Tensor::zeros([k, rt.gdp_v_width()], device),
            s: Tensor::zeros([rt.gdp_state_rows(), rt.gdp_qk_dim], device),
        }
    }
}

/// Causal depthwise conv (kernel `k`) over one stream then SiLU, advancing the
/// oldest-first history. `hist: [k-1, W]`, `x: [1, W]`, `w: [W, k]` -> `[1, W]`.
/// Tap `t` pairs the `t`-th oldest window entry with `w[:, t]`, matching the
/// checkpoint's causal conv (oldest input times `w[:, 0]`).
fn conv_stream<B: Backend>(
    hist: &mut Tensor<B, 2>,
    w: &Tensor<B, 2>,
    x: &Tensor<B, 2>,
) -> Tensor<B, 2> {
    let window = Tensor::cat(vec![hist.clone(), x.clone()], 0); // [k, W]
                                                                // acc[c] = sum_t window[t, c] * w[c, t]
    let acc = (window.clone().transpose() * w.clone()).sum_dim(1); // [W, 1]
    let out = silu(acc.transpose()); // [1, W]
                                     // the new history is the window without its oldest row (it already ends with x)
    let k = window.dims()[0];
    *hist = window.slice(1..k);
    out
}

impl<B: Backend> GdpW<B> {
    /// One token: `x: [1, dim]` -> `y: [1, dim]`.
    pub fn forward(&self, rt: &Runtime, x: &Tensor<B, 2>, st: &mut GdpState<B>) -> Tensor<B, 2> {
        let hh = rt.gdp_householder;
        let nh = rt.gdp_v_heads;
        let nk = rt.gdp_qk_heads;
        let dk = rt.gdp_qk_dim;
        let dv = rt.gdp_v_dim;
        debug_assert_eq!(nh, nk, "Runtime checks gdp v/qk head counts match");

        let q_raw = project(x.clone(), &self.wq); // [1, dim]
        let k_raw = project(x.clone(), &self.wk); // [1, k_width]
        let v_raw = project(x.clone(), &self.wv); // [1, v_width]

        let q = conv_stream(&mut st.hist_q, &self.conv_q, &q_raw); // [1, dim]
        let k = conv_stream(&mut st.hist_k, &self.conv_k, &k_raw);
        let v = conv_stream(&mut st.hist_v, &self.conv_v, &v_raw);

        // decay[h] = exp(-exp(A_log[h]) * softplus(w_decay[h] . x + dt_bias[h]))
        let z = project(x.clone(), &self.w_decay) + self.dt_bias.clone().unsqueeze::<2>(); // [1, nh]
        let decay = (-self.a_log.clone().unsqueeze::<2>().exp() * softplus(z)).exp(); // [1, nh]

        let beta = sigmoid(project(x.clone(), &self.w_beta)); // [1, hh*nh]

        // khat[kh, i] = l2norm(k[(kh*hh + i)*dk .. ]); qhat[h] = l2norm(q[h*dk..]) * dk^-0.5
        let khat3 = l2_normalize(k.reshape([hh * nk, dk]), 1e-6).reshape([nk, hh, dk]);
        let qhat = l2_normalize(q.reshape([nk, dk]), 1e-6) * (dk as f32).sqrt().recip(); // [nk, dk]

        // S rows: r = h * dv + e; decay once per token, then hh delta steps per row.
        let mut s3 = st.s.clone().reshape([nh, dv, dk]);
        let decay_col = decay.reshape([nh, 1]).repeat_dim(1, dv); // [nh, dv]
        s3 = s3 * decay_col.unsqueeze_dim::<3>(2);
        let beta3 = beta.reshape([nh, hh]);
        let v3 = v.reshape([nh, hh, dv]);
        for i in 0..hh {
            let ki = khat3
                .clone()
                .slice(s![.., i..i + 1, ..])
                .squeeze_dim::<2>(1); // [nk, dk]
                                      // a[h, e] = S[h, e] . khat[kh = h, i]
            let a = (s3.clone() * ki.clone().unsqueeze_dim::<3>(1))
                .sum_dim(2)
                .squeeze_dim::<2>(2); // [nh, dv]
            let vi = v3.clone().slice(s![.., i..i + 1, ..]).squeeze_dim::<2>(1); // [nh, dv]
            let b = beta3.clone().slice(s![.., i..i + 1]); // [nh, 1]
                                                           // coeff[h, e] = beta[h, i] * (v[h, i, e] - a[h, e])
            let coeff = b * (vi - a); // [nh, dv]
            s3 = s3 + coeff.unsqueeze_dim::<3>(2) * ki.unsqueeze_dim::<3>(1);
        }
        // o[h, e] = S[h, e] . qhat[kh = h]
        let o3 = (s3.clone() * qhat.unsqueeze_dim::<3>(1))
            .sum_dim(2)
            .squeeze_dim::<2>(2); // [nh, dv]
        st.s = s3.reshape([nh * dv, dk]);
        let mut o = o3.reshape([1, nh * dv]);

        // o *= silu(wo_gate @ x); per-head RMSNorm over dv; y = wo @ o
        let gate = silu(project(x.clone(), &self.wo_gate)); // [1, nh*dv]
        o = o * gate;
        let o2 = o.reshape([nh, dv]);
        let ow = self.o_norm.clone().reshape([nh, dv]);
        let scale = (o2.clone().powi_scalar(2).mean_dim(1) + rt.norm_eps)
            .sqrt()
            .recip(); // [nh, 1]
        let on = o2 * scale * ow;
        project(on.reshape([1, nh * dv]), &self.wo)
    }
}

/// Build a GDP mixer with random weights (tests).
pub fn random_gdp<B: Backend>(rt: &Runtime, scale: f32, device: &B::Device) -> GdpW<B> {
    use burn::tensor::Distribution;
    let r = |shape: [usize; 2]| {
        Tensor::<B, 2>::random(shape, Distribution::Normal(0.0, f64::from(scale)), device)
    };
    let r1 =
        |n: usize| Tensor::<B, 1>::random([n], Distribution::Normal(0.0, f64::from(scale)), device);
    GdpW {
        wq: r([rt.dim, rt.dim]),
        wk: r([rt.gdp_k_width(), rt.dim]),
        wv: r([rt.gdp_v_width(), rt.dim]),
        conv_q: r([rt.dim, rt.gdp_conv]),
        conv_k: r([rt.gdp_k_width(), rt.gdp_conv]),
        conv_v: r([rt.gdp_v_width(), rt.gdp_conv]),
        w_decay: r([rt.gdp_v_heads, rt.dim]),
        a_log: r1(rt.gdp_v_heads),
        dt_bias: r1(rt.gdp_v_heads),
        w_beta: r([rt.gdp_householder * rt.gdp_v_heads, rt.dim]),
        o_norm: r1(rt.gdp_v_heads * rt.gdp_v_dim),
        wo_gate: r([rt.gdp_v_heads * rt.gdp_v_dim, rt.dim]),
        wo: r([rt.dim, rt.gdp_v_heads * rt.gdp_v_dim]),
    }
}

/// Load a GDP mixer from the checkpoint (plain BF16 projections, no qscale).
pub fn load_gdp<B: Backend>(
    ckpt: &super::weights::Checkpoint,
    layer: usize,
    device: &B::Device,
) -> Result<GdpW<B>, super::CheckpointError> {
    let p = format!("layers.{layer}.attention.");
    let f = |name: &str| -> Result<Tensor<B, 2>, super::CheckpointError> {
        let d = ckpt.tensor_f32(&format!("{p}{name}"))?;
        Ok(Tensor::from_data(d, device))
    };
    let f1 = |name: &str| -> Result<Tensor<B, 1>, super::CheckpointError> {
        let d = ckpt.tensor_f32(&format!("{p}{name}"))?;
        let n = d.shape.dims::<1>()[0];
        Ok(Tensor::<B, 1>::from_data(d, device).reshape([n]))
    };
    Ok(GdpW {
        wq: f("wq.weight")?,
        wk: f("wk.weight")?,
        wv: f("wv.weight")?,
        conv_q: f("q_conv1d.weight")?,
        conv_k: f("k_conv1d.weight")?,
        conv_v: f("v_conv1d.weight")?,
        w_decay: f("w_decay.weight")?,
        a_log: f1("decay.A_log")?,
        dt_bias: f1("decay.dt_bias")?,
        w_beta: f("w_beta.weight")?,
        o_norm: f1("o_norm.weight")?,
        wo_gate: f("wo_gate.weight")?,
        wo: f("wo.weight")?,
    })
}
