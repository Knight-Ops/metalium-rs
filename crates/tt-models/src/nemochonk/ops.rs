//! The elementwise and norm ops the NemoChonk forward uses, as Burn tensor functions.
//! Formulas are the ones of `kernel-specs.md` §7 (burn-vllm `docs/kernel-specs.md`):
//! plain RMSNorm (weight, no centering), biased LayerNorm for the DSA indexer, L2
//! normalization for the GDP heads, and the clamped squared ReLU of `ffn_type`.

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

/// `y = x @ w^T` for `x: [1, in]`, `w: [out, in]` — a projection whose weight is stored
/// row-major `[out, in]`, as the checkpoint stores it.
pub fn project<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 2>) -> Tensor<B, 2> {
    x.matmul(w.clone().transpose())
}

/// RMSNorm with a plain weight: `x * (mean(x^2) + eps)^-1/2 * w`, over the last dim.
/// On the card, one native op ([`burn_tt::rms_norm`]: `x / sqrt(mean(x^2)+eps) * w` — the
/// same formula, the division rounding where this composition rounds the reciprocal;
/// both within the performance contract, ADR 0008). `mean_dim` keeps the reduced dim, so
/// the `[1, 1]` scale broadcasts against `x`.
pub fn rms_norm<B: Backend>(x: Tensor<B, 2>, w: &Tensor<B, 1>, eps: f32) -> Tensor<B, 2> {
    if let Some(y) = burn_tt::rms_norm(&x, w, f64::from(eps)) {
        return y;
    }
    let mean = x.clone().powi_scalar(2).mean_dim(1); // [1, 1]
    let scale = (mean + eps).sqrt().recip();
    x * scale * w.clone().unsqueeze_dim::<2>(0) // [1, dim]
}

/// LayerNorm with weight and bias: mean-centered, biased variance, `eps` inside the sqrt.
pub fn layer_norm<B: Backend>(
    x: Tensor<B, 2>,
    w: &Tensor<B, 1>,
    b: &Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 2> {
    let mean = x.clone().mean_dim(1); // [1, 1]
    let d = x - mean;
    let var = d.clone().powi_scalar(2).mean_dim(1);
    let inv = (var + eps).sqrt().recip();
    d * inv * w.clone().unsqueeze_dim::<2>(0) + b.clone().unsqueeze_dim::<2>(0)
}

/// L2-normalize each row: `x / sqrt(sum(x^2) + eps)`.
pub fn l2_normalize<B: Backend>(x: Tensor<B, 2>, eps: f32) -> Tensor<B, 2> {
    let n2 = x.clone().powi_scalar(2).sum_dim(1); // [rows, 1]
    x * (n2 + eps).sqrt().recip()
}

/// `softplus(z) = ln(1 + e^z)`, computed stably.
pub fn softplus<B: Backend>(z: Tensor<B, 2>) -> Tensor<B, 2> {
    let t = z.clone().exp();
    (Tensor::ones_like(&z) + t).log()
}

/// The squared-ReLU clamp of `ffn_type: squared_relu`: `(s * tanh(relu(h) / s))^2`.
pub fn srelu<B: Backend>(h: Tensor<B, 2>, s: f32) -> Tensor<B, 2> {
    let r = h.clamp_min(0.0);
    let t = (r / s).tanh();
    (t * s).powi_scalar(2)
}

/// The retention logit that makes `r = 1 - max_forget * sigmoid(-z)` equal `init`.
pub fn retention_logit(init: f32, max_forget: f32) -> f32 {
    // sigmoid(-z) = (1 - init) / max_forget = p  =>  z = ln((1 - p) / p)
    let p = (1.0 - init) / max_forget;
    ((1.0 - p) / p).ln()
}
