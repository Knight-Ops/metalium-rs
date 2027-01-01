//! What the gates of data-parallel training share: the host's fold of several cards' parts (`step293`, `step296`),
//! and a model of one layer with its batches (`step295`, `step296`).
//! Each gate includes it with `mod dp_support;` and uses what it needs.
#![allow(dead_code)]

use burn::backend::Autodiff;
use burn::module::{Module, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};
use burn_tt::distributed::ReduceOp;
use burn_tt::{TtBackend, TtDevice};
use tt_mnist::trace::{primitive_float, TrainingBackend};

/// The parts summed in rank order, as every card must hold them.
pub fn host_fold(parts: &[Vec<f32>], op: ReduceOp) -> Vec<f32> {
    let scale = 1.0f32 / parts.len() as f32;
    (0..parts[0].len())
        .map(|i| {
            let s = parts[1..].iter().fold(parts[0][i], |acc, p| acc + p[i]);
            match op {
                ReduceOp::Sum => s,
                ReduceOp::Mean => s * scale,
            }
        })
        .collect()
}

pub type Ad = Autodiff<TtBackend>;

pub const ROWS: usize = 32;
pub const D_IN: usize = 64;
pub const D_OUT: usize = 16;
pub const STEPS: usize = 3;
pub const LR: f64 = 0.25;

/// A classifier of one layer.
#[derive(Module, Debug)]
pub struct Lin<B: Backend> {
    pub l: Linear<B>,
}

pub fn unit(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 33) as f64 / (1u64 << 30) as f64 - 1.0) as f32
}

/// The same weights at every call.
pub fn model<B: TrainingBackend>(device: &TtDevice) -> Lin<B> {
    let mut s = 0x5eed;
    let w: Vec<f32> = (0..D_IN * D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    let b: Vec<f32> = (0..D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    Lin {
        l: Linear {
            weight: Param::from_tensor(Tensor::from_data(
                TensorData::new(w, [D_IN, D_OUT]),
                device,
            )),
            bias: Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(b, [D_OUT]),
                device,
            ))),
        },
    }
}

/// Rank `r`'s batch at `step`: inputs and labels.
pub fn batch(step: usize, r: usize) -> (Vec<f32>, Vec<i32>) {
    let mut s = (step * 7 + r * 13 + 1) as u64;
    let x = (0..ROWS * D_IN).map(|_| unit(&mut s)).collect();
    let y = (0..ROWS)
        .map(|i| ((i * 5 + step * 3 + r) % D_OUT) as i32)
        .collect();
    (x, y)
}

pub fn loss_of<B: TrainingBackend>(
    m: &Lin<B>,
    x: Tensor<B, 2>,
    y: Tensor<B, 1, Int>,
) -> Tensor<B, 1> {
    CrossEntropyLossConfig::new()
        .init(&x.device())
        .forward(m.l.forward(x), y)
}

/// [`batch`] on `device`.
pub fn tensors<B: TrainingBackend>(
    step: usize,
    r: usize,
    device: &TtDevice,
) -> (Tensor<B, 2>, Tensor<B, 1, Int>) {
    let (x, y) = batch(step, r);
    (
        Tensor::from_data(TensorData::new(x, [ROWS, D_IN]), device),
        Tensor::from_data(TensorData::new(y, [ROWS]), device),
    )
}

/// The weight's and the bias's bits.
pub fn weights<B: TrainingBackend>(m: &Lin<B>) -> Vec<u32> {
    // From the card: a parameter the traces update in place keeps its stale initial host copy.
    let read = |t: Tensor<B, 1>| primitive_float(t).download_device();
    let mut v: Vec<u32> = Vec::new();
    for t in [
        read(m.l.weight.val().flatten(0, 1)),
        read(m.l.bias.as_ref().unwrap().val()),
    ] {
        v.extend(t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits));
    }
    v
}
