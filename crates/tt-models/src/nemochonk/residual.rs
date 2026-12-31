//! The wide residual (`kernel-specs.md` §7.6): `wide_streams` streams of the hidden
//! width, each sublayer reading a sigmoid-mixed sum and writing with a write factor in
//! `(0, 2)` and a retention in `(1 - max_forget, 1)`.
//!
//! Every stream starts as the token embedding (`wide_embedding` repeats it into all
//! streams), and the final readout uses the model-level `wide_residual_readout.read_logit`.

use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::runtime::Runtime;

/// The wide-residual state of one sequence: the streams and the currently active
/// connection logits (the assembly sets them from the sublayer's connection tensors
/// before each read/write).
#[derive(Debug, Clone)]
pub struct WideResidual<B: Backend> {
    /// `[streams, dim]`.
    pub streams: Tensor<B, 2>,
    /// `[streams]` — set by the caller before each read.
    pub read_logit: Tensor<B, 1>,
    pub max_forget: f32,
}

impl<B: Backend> WideResidual<B> {
    /// Zeroed streams.
    pub fn new(rt: &Runtime, device: &B::Device) -> Self {
        Self {
            streams: Tensor::zeros([rt.wide_streams, rt.dim], device),
            read_logit: Tensor::zeros([rt.wide_streams], device),
            max_forget: rt.max_forget,
        }
    }

    /// Every stream starts as the token embedding: `S_s = embed` for all `s`.
    pub fn init_embedding(&mut self, emb: Tensor<B, 1>) {
        let e = emb.unsqueeze::<2>(); // [1, dim] (unsqueeze prepends the singleton)
        self.streams = e.repeat_dim(0, self.streams.dims()[0]);
    }

    fn read_with(&self, logit: &Tensor<B, 1>) -> Tensor<B, 1> {
        let p = sigmoid(logit.clone()).unsqueeze_dim::<2>(1); // [streams, 1]
        (self.streams.clone() * p).sum_dim(0).squeeze_dim::<1>(0) // [dim]
    }

    /// The residual handed to the next block: `sum_s sigmoid(read_logit_s) S_s`.
    pub fn read(&self) -> Tensor<B, 1> {
        self.read_with(&self.read_logit)
    }

    /// The final residual, read with the model-level readout logits.
    pub fn readout(&self, readout_logit: &Tensor<B, 1>) -> Tensor<B, 1> {
        self.read_with(readout_logit)
    }

    /// `S_s <- r_s S_s + u_s y` with the connection write scale `u` and retention `r`
    /// (`WideResidual::scales`).
    pub fn write(&mut self, y: Tensor<B, 1>, u: &Tensor<B, 1>, r: &Tensor<B, 1>) {
        let u = u.clone().unsqueeze_dim::<2>(1); // [streams, 1]
        let r = r.clone().unsqueeze_dim::<2>(1);
        let yv = y.unsqueeze_dim::<2>(0); // [1, dim]
        self.streams = self.streams.clone() * r + yv * u;
    }

    /// The write scale `u = 2 sigmoid(write_logit)` and retention
    /// `r = 1 - max_forget sigmoid(-retention_logit)` of a connection, computed once.
    pub fn scales(
        write_logit: &Tensor<B, 1>,
        retention_logit: &Tensor<B, 1>,
        max_forget: f32,
    ) -> (Tensor<B, 1>, Tensor<B, 1>) {
        let u = sigmoid(write_logit.clone()) * 2.0;
        let r = Tensor::ones_like(retention_logit)
            - sigmoid(retention_logit.clone().neg()) * max_forget;
        (u, r)
    }
}
