//! The classifiers `--model mnist` and `--model cnn` train, and their initial weights.

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};

use crate::{BATCH, CLASSES, PIXELS};

#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    layers: Vec<Linear<B>>,
    #[module(skip)]
    act: Act,
}

/// The hidden layer's activation (`--activation`): Burn's own functions, so
/// the example exercises whatever burn-tt runs of them on the card -- and
/// shows native execution and transfer costs in its timings.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Act {
    Relu,
    LeakyRelu,
    Gelu,
    Tanh,
    Sigmoid,
    Silu,
    HardSigmoid,
}

impl Act {
    const ALL: [Act; 7] = [
        Act::Relu,
        Act::LeakyRelu,
        Act::Gelu,
        Act::Tanh,
        Act::Sigmoid,
        Act::Silu,
        Act::HardSigmoid,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            Act::Relu => "relu",
            Act::LeakyRelu => "leaky-relu",
            Act::Gelu => "gelu",
            Act::Tanh => "tanh",
            Act::Sigmoid => "sigmoid",
            Act::Silu => "silu",
            Act::HardSigmoid => "hard-sigmoid",
        }
    }

    pub(super) fn named(name: &str) -> Option<Self> {
        Act::ALL.into_iter().find(|a| a.name() == name)
    }

    fn apply<B: Backend>(self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        match self {
            Act::Relu => activation::relu(x),
            Act::LeakyRelu => activation::leaky_relu(x, 0.01),
            Act::Gelu => activation::gelu(x),
            Act::Tanh => activation::tanh(x),
            Act::Sigmoid => activation::sigmoid(x),
            Act::Silu => activation::silu(x),
            Act::HardSigmoid => activation::hard_sigmoid(x, 0.2, 0.5),
        }
    }
}

/// A classifier's initial weights, drawn once so the card and the host start the same, and what
/// it stores them and its activations in.
pub(super) struct Init {
    pub(super) dtype: DType,
    net: Net,
}

enum Net {
    /// Each layer's weight and bias, and the activation between the layers.
    Mlp {
        layers: Vec<(TensorData, TensorData)>,
        act: Act,
    },
    Cnn(Box<tt_mnist::cnn::Init>),
}

impl Init {
    pub(super) fn mlp(hidden: &[usize], act: Act, dtype: DType) -> Self {
        let layers = layers(hidden);
        Self {
            dtype,
            net: Net::Mlp { layers, act },
        }
    }

    pub(super) fn cnn(dtype: DType) -> Self {
        Self {
            dtype,
            net: Net::Cnn(Box::default()),
        }
    }

    /// Test images a forward pass takes at once when accuracy is measured.
    pub(super) fn eval_batch(&self) -> usize {
        match self.net {
            Net::Mlp { .. } => 1000,
            Net::Cnn(_) => BATCH,
        }
    }
}

/// An MLP's weights and biases, `hidden` its hidden layer sizes.
fn layers(hidden: &[usize]) -> Vec<(TensorData, TensorData)> {
    let mut s: u64 = 0x3a15;
    let mut unit = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 33) as f64 / (1u64 << 30) as f64 - 1.0) as f32
    };
    let mut layer = |d_in: usize, d_out: usize| {
        let k = 1.0 / (d_in as f32).sqrt();
        let w: Vec<f32> = (0..d_in * d_out).map(|_| unit() * k).collect();
        let b: Vec<f32> = (0..d_out).map(|_| unit() * k).collect();
        (
            TensorData::new(w, [d_in, d_out]),
            TensorData::new(b, [d_out]),
        )
    };
    let mut layers = Vec::new();
    let mut prev = PIXELS;
    for &h in hidden {
        layers.push(layer(prev, h));
        prev = h;
    }
    layers.push(layer(prev, CLASSES));
    layers
}

impl<B: Backend> Mlp<B> {
    fn new(
        layers: &[(TensorData, TensorData)],
        act: Act,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        let linear = |(w, b): &(TensorData, TensorData)| Linear {
            weight: Param::from_tensor(Tensor::from_data(w.clone(), (device, dtype))),
            bias: Some(Param::from_tensor(Tensor::from_data(
                b.clone(),
                (device, dtype),
            ))),
        };
        Mlp {
            layers: layers.iter().map(linear).collect(),
            act,
        }
    }

    fn forward(&self, mut x: Tensor<B, 2>) -> Tensor<B, 2> {
        let n = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(x);
            if i + 1 < n {
                x = self.act.apply(x);
            }
        }
        x
    }
}

/// Both classifiers use the same optimizer, resident dataset and trace paths. Exactly one is
/// there: an enum would be as large as the CNN for either, and Burn has no `Module` for a `Box`.
#[derive(Module, Debug)]
pub(super) struct Classifier<B: Backend> {
    mlp: Option<Mlp<B>>,
    cnn: Option<tt_mnist::cnn::Cnn<B>>,
}

impl<B: Backend> Classifier<B> {
    pub(super) fn new(init: &Init, device: &B::Device) -> Self {
        let dtype = init.dtype;
        match &init.net {
            Net::Mlp { layers, act } => Self {
                mlp: Some(Mlp::new(layers, *act, dtype, device)),
                cnn: None,
            },
            Net::Cnn(cnn) => Self {
                mlp: None,
                cnn: Some(tt_mnist::cnn::Cnn::new(cnn, dtype, device)),
            },
        }
    }

    pub(super) fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        match &self.cnn {
            Some(cnn) => cnn.forward(x),
            None => self.mlp.as_ref().expect("one of the two").forward(x),
        }
    }
}
