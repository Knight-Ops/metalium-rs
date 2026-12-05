//! Qwen4's hyper-connections: the residual is `hc_count` streams of the hidden width, side by side
//! in one `[.., hc_count * hidden]` row (`Qwen4MoeTextGatedResidual`).
//!
//! Reading a block's input from the streams `x`:
//! - `xn = norm(x)`, an RMSNorm over each stream's `hidden` features with scale `1 + w` ([`GroupedNorm`]);
//! - `m = sigmoid(up(silu(down(xn) / S)))`, where `down` is `S·H -> R` and `up` is `R -> S·H`;
//! - the input is `mean over streams of (m * xn)`, `hidden` wide;
//! - the injection weights are `w = 2 sigmoid(inject(xn) / S)`, one per stream.
//!
//! Writing the block's output `y` back: `x_s += w_s y` for every stream `s` ([`write`]). The
//! model's last read (`hyper_connection_mixer`) has no `inject`; its mean is the head's input. All
//! of it is computed in F32, as the reference's F32 model does.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

/// An RMSNorm over groups of `group` features (`Qwen4MoeTextRMSNorm` with `group_size`), its scale
/// `1 + weight` per feature, in F32.
#[derive(Module, Debug)]
pub struct GroupedNorm<B: Backend> {
    pub(crate) weight: Param<Tensor<B, 1>>,
    eps: f64,
    group: usize,
}

impl<B: Backend> GroupedNorm<B> {
    pub(crate) fn new(width: usize, group: usize, eps: f64, device: &B::Device) -> Self {
        assert!(
            group > 0 && width % group == 0,
            "{width} features in groups of {group}"
        );
        Self {
            weight: Param::from_tensor(Tensor::zeros([width], device)),
            eps,
            group,
        }
    }

    /// `x` (`[n, t, width]`) normalised per group and scaled, in F32.
    pub(crate) fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [n, t, width] = x.dims();
        let x = x
            .cast(DType::F32)
            .reshape([n, t, width / self.group, self.group]);
        let mean_square = (x.clone() * x.clone()).mean_dim(3);
        let normed = x * mean_square.add_scalar(self.eps).sqrt().recip();
        let scale = self.weight.val().cast(DType::F32).add_scalar(1.0);
        normed.reshape([n, t, width]) * scale.unsqueeze::<3>()
    }
}

fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

/// One block's read from the streams (`attn_hyper_connection`, `mlp_hyper_connection`), or the
/// model's last read (`hyper_connection_mixer`), which has no `block_inject_weight`.
#[derive(Module, Debug)]
pub struct HyperConnection<B: Backend> {
    pub(crate) hc_norm: GroupedNorm<B>,
    pub(crate) input_mix_weight_down: Linear<B>,
    pub(crate) input_mix_weight_up: Linear<B>,
    pub(crate) block_inject_weight: Option<Linear<B>>,
    streams: usize,
}

impl<B: Backend> HyperConnection<B> {
    /// A read over `streams` streams of `hidden` features through a `lowrank` bottleneck, with
    /// injection weights when `inject`.
    pub fn new(
        streams: usize,
        hidden: usize,
        lowrank: usize,
        eps: f64,
        inject: bool,
        device: &B::Device,
    ) -> Self {
        let width = streams * hidden;
        Self {
            hc_norm: GroupedNorm::new(width, hidden, eps, device),
            input_mix_weight_down: linear(width, lowrank, device),
            input_mix_weight_up: linear(lowrank, width, device),
            block_inject_weight: inject.then(|| linear(width, streams, device)),
            streams,
        }
    }

    /// The block input `[n, t, hidden]` read from the streams `x` (`[n, t, streams * hidden]`),
    /// and, for a block's read, its injection weights `[n, t, streams]`.
    pub fn read(&self, x: Tensor<B, 3>) -> (Tensor<B, 3>, Option<Tensor<B, 3>>) {
        let [n, t, width] = x.dims();
        let s = self.streams;
        let xn = self.hc_norm.forward(x);
        let m = silu(
            self.input_mix_weight_down
                .forward(xn.clone())
                .div_scalar(s as f64),
        );
        let m = sigmoid(self.input_mix_weight_up.forward(m));
        let mixed = (m * xn.clone())
            .reshape([n, t, s, width / s])
            .mean_dim(2)
            .reshape([n, t, width / s]);
        let w = self
            .block_inject_weight
            .as_ref()
            .map(|inject| sigmoid(inject.forward(xn).div_scalar(s as f64)).mul_scalar(2.0));
        (mixed, w)
    }
}

/// The streams `x` (`[n, t, streams * hidden]`) after a block's output `y` (`[n, t, hidden]`) is
/// added to each with its weight `w` (`[n, t, streams]`): `x_s + w_s y`.
pub fn write<B: Backend>(x: Tensor<B, 3>, y: Tensor<B, 3>, w: Tensor<B, 3>) -> Tensor<B, 3> {
    let [n, t, width] = x.dims();
    assert_eq!(
        width % w.dims()[2],
        0,
        "{width} features over {} streams",
        w.dims()[2]
    );
    let injection = y.cast(DType::F32).unsqueeze_dim::<4>(2) * w.unsqueeze_dim::<4>(3);
    x.cast(DType::F32) + injection.reshape([n, t, width])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Distribution, TensorData};
    use burn_flex::{Flex, FlexDevice};

    fn values<const D: usize>(t: Tensor<Flex, D>) -> Vec<f32> {
        t.into_data().to_vec::<f32>().unwrap()
    }

    fn sig(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// The read and write against the reference's formula computed directly in f64, on random
    /// weights: two tokens, three streams of five features, a bottleneck of four.
    #[test]
    fn a_read_and_a_write_are_the_references_formula() {
        let dev = FlexDevice;
        let (s, h, r, t) = (3, 5, 4, 2);
        let mut hc = HyperConnection::<Flex>::new(s, h, r, 1e-6, true, &dev);
        let rand = |shape: [usize; 2]| {
            Tensor::<Flex, 2>::random(shape, Distribution::Normal(0.0, 0.5), &dev)
        };
        hc.hc_norm.weight = Param::from_tensor(Tensor::random(
            [s * h],
            Distribution::Normal(0.0, 0.3),
            &dev,
        ));
        hc.input_mix_weight_down.weight = Param::from_tensor(rand([s * h, r]));
        hc.input_mix_weight_up.weight = Param::from_tensor(rand([r, s * h]));
        hc.block_inject_weight.as_mut().unwrap().weight = Param::from_tensor(rand([s * h, s]));
        let x = Tensor::<Flex, 3>::random([1, t, s * h], Distribution::Normal(0.0, 1.0), &dev);
        let y = Tensor::<Flex, 3>::random([1, t, h], Distribution::Normal(0.0, 1.0), &dev);

        let (mixed, w) = hc.read(x.clone());
        let w = w.unwrap();
        let written = write(x.clone(), y.clone(), w.clone());

        let f64s = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
        let (xv, yv) = (f64s(values(x)), f64s(values(y)));
        let g = f64s(values(hc.hc_norm.weight.val()));
        let down = f64s(values(hc.input_mix_weight_down.weight.val())); // [in, out]
        let up = f64s(values(hc.input_mix_weight_up.weight.val()));
        let inj = f64s(values(
            hc.block_inject_weight.as_ref().unwrap().weight.val(),
        ));
        let (mixed, w, written) = (values(mixed), values(w), values(written));
        for tok in 0..t {
            let row = &xv[tok * s * h..][..s * h];
            let mut xn = vec![0.0; s * h];
            for st in 0..s {
                let part = &row[st * h..][..h];
                let rms = (part.iter().map(|v| v * v).sum::<f64>() / h as f64 + 1e-6).sqrt();
                for f in 0..h {
                    xn[st * h + f] = part[f] / rms * (1.0 + g[st * h + f]);
                }
            }
            let mm = |v: &[f64], m: &[f64], out: usize| -> Vec<f64> {
                (0..out)
                    .map(|o| (0..v.len()).map(|i| v[i] * m[i * out + o]).sum())
                    .collect()
            };
            let low: Vec<f64> = mm(&xn, &down, r)
                .into_iter()
                .map(|v| {
                    let v = v / s as f64;
                    v * sig(v)
                })
                .collect();
            let m: Vec<f64> = mm(&low, &up, s * h).into_iter().map(sig).collect();
            let wv: Vec<f64> = mm(&xn, &inj, s)
                .into_iter()
                .map(|v| 2.0 * sig(v / s as f64))
                .collect();
            for f in 0..h {
                let want = (0..s).map(|st| m[st * h + f] * xn[st * h + f]).sum::<f64>() / s as f64;
                let got = mixed[tok * h + f] as f64;
                assert!(
                    (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "mixed {tok} {f}: {got} vs {want}"
                );
            }
            for st in 0..s {
                let got = w[tok * s + st] as f64;
                assert!(
                    (got - wv[st]).abs() <= 1e-5,
                    "w {tok} {st}: {got} vs {}",
                    wv[st]
                );
                for f in 0..h {
                    let want = row[st * h + f] + wv[st] * yv[tok * h + f];
                    let got = written[tok * s * h + st * h + f] as f64;
                    assert!(
                        (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                        "x {tok} {st} {f}"
                    );
                }
            }
        }
    }

    /// With zero mix weights every stream gets the gate `sigmoid(0) = 1/2`, and the injection weight
    /// is `2 sigmoid(0) = 1`: the read is half the mean of the normalised streams, and the write
    /// adds the output to each stream unchanged.
    #[test]
    fn zero_weights_read_half_the_mean_and_write_unweighted() {
        let dev = FlexDevice;
        let mut hc = HyperConnection::<Flex>::new(2, 2, 2, 0.0, true, &dev);
        hc.input_mix_weight_down.weight = Param::from_tensor(Tensor::zeros([4, 2], &dev));
        hc.input_mix_weight_up.weight = Param::from_tensor(Tensor::zeros([2, 4], &dev));
        hc.block_inject_weight.as_mut().unwrap().weight =
            Param::from_tensor(Tensor::zeros([4, 2], &dev));
        // Streams [3, 4] and [-1, 1]: normalised [0.848528, 1.131371] and [-1, 1].
        let x = Tensor::<Flex, 3>::from_data(
            TensorData::new(vec![3.0f32, 4.0, -1.0, 1.0], [1, 1, 4]),
            &dev,
        );
        let (mixed, w) = hc.read(x.clone());
        let mixed = values(mixed);
        let a = 3.0 / (12.5f32).sqrt();
        let b = 4.0 / (12.5f32).sqrt();
        assert!((mixed[0] - 0.25 * (a - 1.0)).abs() < 1e-6, "{mixed:?}");
        assert!((mixed[1] - 0.25 * (b + 1.0)).abs() < 1e-6, "{mixed:?}");
        let y = Tensor::<Flex, 3>::from_data(TensorData::new(vec![10.0f32, 20.0], [1, 1, 2]), &dev);
        assert_eq!(values(write(x, y, w.unwrap())), vec![13.0, 24.0, 9.0, 21.0]);
    }
}
