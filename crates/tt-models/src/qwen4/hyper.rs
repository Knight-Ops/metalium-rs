//! Qwen4's hyper-connections: the residual is `hc_count` streams of the hidden width, side by side
//! in one `[.., hc_count * hidden]` row (`Qwen4MoeTextGatedResidual`).
//!
//! Reading a block's input from the streams `x`:
//! - `xn = norm(x)`, an RMSNorm over each stream's `hidden` features with scale `1 + w` ([`GroupedNorm`]);
//! - `m = sigmoid(up(silu(down(xn) / S)))`, where `down` is `S·H -> R` and `up` is `R -> S·H`;
//! - the input is `mean over streams of (m * xn)`, `hidden` wide;
//! - the injection weights are `w = 2 sigmoid(inject(xn) / S)`, one per stream.
//!
//! Writing the block's output `y` back: `x_s += w_s y` for every stream `s` ([`write()`]). The
//! model's last read (`hyper_connection_mixer`) has no `inject`; its mean is the head's input. All
//! of it is computed in F32, as the reference's F32 model does.

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use crate::nn::{linear, rms};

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

    pub(crate) fn scale(&self) -> Tensor<B, 1> {
        self.weight.val().cast(DType::F32).add_scalar(1.0)
    }

    pub(crate) fn eps(&self) -> f64 {
        self.eps
    }

    /// `x` (`[n, t, width]`) normalised per group and scaled, in F32.
    ///
    /// From [`SLICED_ROWS`] rows each group is a column slice of `x`, not a reshape to
    /// `[n, t, groups, group]`: that reshape puts the groups down the rows, so a device stores
    /// it as a repacked copy that grows with the rows (59% of a
    /// 128-row chunk's trace entries on four layers). Below it the reshape is the cheaper.
    pub(crate) fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [n, t, width] = x.dims();
        let x = x.cast(DType::F32);
        let scale = self.weight.val().cast(DType::F32).add_scalar(1.0);
        if n * t < SLICED_ROWS {
            // One op with these bits where the backend runs it.
            let (group, eps) = (self.group, self.eps);
            if let Some(y) = burn_tt::rms_norm_grouped_by_reciprocal(&x, &scale, group, eps) {
                return y;
            }
            let normed = rms(x.reshape([n, t, width / self.group, self.group]), self.eps);
            return normed.reshape([n, t, width]) * scale.unsqueeze::<3>();
        }
        // One op where the backend runs a grouped norm (each group divided by its statistic, the
        // composition below multiplies by its reciprocal: a few ulp apart, ADR 0008).
        if let Some(y) = burn_tt::rms_norm_grouped(&x, &scale, self.group, self.eps) {
            return y;
        }
        let normed = (0..width / self.group)
            .map(|g| rms(x.clone().narrow(2, g * self.group, self.group), self.eps))
            .collect();
        Tensor::cat(normed, 2) * scale.unsqueeze::<3>()
    }
}

/// The rows from which the stream norms and the streams' mean read column slices rather than
/// reshaping (a tile's rows): below it the reshape's copy is small and the slices' extra ops
/// cost more (the dummy's Qwen4 decode step, four layers: 258 ops reshaped, 304 sliced).
const SLICED_ROWS: usize = 32;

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
        let xn = self.hc_norm.forward(x);
        self.read_from_normed(xn)
    }

    /// [`Self::read`] starting from already-normalised streams `xn`.
    pub(crate) fn read_from_normed(
        &self,
        xn: Tensor<B, 3>,
    ) -> (Tensor<B, 3>, Option<Tensor<B, 3>>) {
        let [n, t, width] = xn.dims();
        let s = self.streams;
        let m_low = silu(
            self.input_mix_weight_down
                .forward(xn.clone())
                .div_scalar(s as f64),
        );
        let hidden = width / s;
        let mixed = if n * t >= SLICED_ROWS {
            burn_tt::hyper_read_mix(&m_low, &self.input_mix_weight_up.weight.val(), &xn, s)
        } else {
            None
        }
        .unwrap_or_else(|| {
            let m = sigmoid(self.input_mix_weight_up.forward(m_low));
            // From `SLICED_ROWS` rows, the mean over the streams as a sum of their column slices:
            // `mean_dim` over the stream axis of `[n, t, s, hidden]` moves that axis into the
            // columns first, a copy padded from `s` to a tile's 32 columns.
            let gated = m * xn.clone();
            if n * t < SLICED_ROWS {
                gated
                    .reshape([n, t, s, hidden])
                    .mean_dim(2)
                    .reshape([n, t, hidden])
            } else {
                (1..s)
                    .fold(gated.clone().narrow(2, 0, hidden), |sum, i| {
                        sum + gated.clone().narrow(2, i * hidden, hidden)
                    })
                    .div_scalar(s as f64)
            }
        });
        // The backend's own sigmoid wherever the stream puts it (`burn_tt::sigmoid`): on `Tt` this
        // product reads `xn` while the mean's graph is still open, so Burn's composed sigmoid
        // after it would run as its eight ops, with other bits (`step425_tt_native_sigmoid`).
        let w = self.block_inject_weight.as_ref().map(|inject| {
            burn_tt::sigmoid(row_by_row(inject, xn).div_scalar(s as f64)).mul_scalar(2.0)
        });
        (mixed, w)
    }

    /// Fuse the previous block's residual [`write()`] with this block's [`Self::read`]: returns
    /// `(x_next, mixed, w_next)`, keeping `x_next` wholly in L1 between write and norm when
    /// `burn_tt::hyper_write_norm` takes it. Fewer rows are one op where `burn_tt::hyper_boundary` takes
    /// them.
    pub fn write_and_read(
        &self,
        x: Tensor<B, 3>,
        y: Tensor<B, 3>,
        w_prev: Tensor<B, 3>,
    ) -> (Tensor<B, 3>, Tensor<B, 3>, Option<Tensor<B, 3>>) {
        let [n, t, _] = x.dims();
        if n * t >= SLICED_ROWS {
            let scale = self.hc_norm.weight.val().cast(DType::F32).add_scalar(1.0);
            if let Some((x_next, xn)) =
                burn_tt::hyper_write_norm(&x, &y, &w_prev, &scale, self.streams, self.hc_norm.eps)
            {
                let (mixed, w_next) = self.read_from_normed(xn);
                return (x_next, mixed, w_next);
            }
        } else if let Some((x_next, mixed, w_next)) = self.few_rows(&x, &y, &w_prev) {
            return (x_next, mixed, Some(w_next));
        }
        let x_next = write(x, y, w_prev);
        let (mixed, w_next) = self.read(x_next.clone());
        (x_next, mixed, w_next)
    }

    /// [`Self::write_and_read`] of fewer than [`SLICED_ROWS`] rows as one op; `None` where the backend
    /// has none for them, and for a read without weights for a next block.
    fn few_rows(
        &self,
        x: &Tensor<B, 3>,
        y: &Tensor<B, 3>,
        w: &Tensor<B, 3>,
    ) -> Option<(Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>)> {
        let (down, up) = (&self.input_mix_weight_down, &self.input_mix_weight_up);
        let inject = self.block_inject_weight.as_ref()?;
        if [down, up, inject].iter().any(|l| l.bias.is_some()) {
            return None;
        }
        let float = |t: &Tensor<B, 3>| t.clone().cast(DType::F32);
        let read = burn_tt::HyperRead {
            scale: &self.hc_norm.scale(),
            eps: self.hc_norm.eps(),
            down: &down.weight.val(),
            up: &up.weight.val(),
            inject: &inject.weight.val(),
        };
        burn_tt::hyper_boundary(&float(x), &float(y), &float(w), read).map(Into::into)
    }
}

/// `layer` of a few rows (2 to `SLICED_ROWS`), each row its own product of its packed row: a routed
/// product that chooses every block in order. The plain product of a few rows reads two faces of every
/// tile of `K` on one unit (159 us at `[3, 8192] @ [8192, 4]` against 74 so). `layer`'s
/// own forward where the backend has no routed product.
fn row_by_row<B: Backend>(layer: &Linear<B>, x: Tensor<B, 3>) -> Tensor<B, 3> {
    const BLOCK: usize = 32;
    let [n, t, k] = x.dims();
    let blocks = k / (32 * BLOCK);
    if (2..SLICED_ROWS).contains(&(n * t)) && layer.bias.is_none() && blocks * 32 * BLOCK == k {
        let ids = Tensor::<B, 1, Int>::arange(0..blocks as i64, &x.device())
            .reshape([1, blocks])
            .expand([n * t, blocks]);
        let w = layer.weight.val();
        let cols = w.dims()[1];
        let flat = x.clone().reshape([n * t, k]);
        let rows = burn_tt::Routed::Rows;
        if let Some(y) = burn_tt::matmul_routed(&flat, &w, &ids, [0, blocks], BLOCK, rows) {
            return y.reshape([n, t, cols]);
        }
    }
    layer.forward(x)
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
    let y = y.cast(DType::F32);
    let streams = w.dims()[2];
    if n * t < SLICED_ROWS {
        let injection = y.unsqueeze_dim::<4>(2) * w.unsqueeze_dim::<4>(3);
        return x.cast(DType::F32) + injection.reshape([n, t, width]);
    }
    // From `SLICED_ROWS` rows, each stream's product with its weight column, side by side: the
    // broadcast to `[n, t, streams, hidden]` above is a copy that grows with the rows.
    let injection = (0..streams)
        .map(|i| y.clone() * w.clone().narrow(2, i, 1))
        .collect();
    x.cast(DType::F32) + Tensor::cat(injection, 2)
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

    /// From `SLICED_ROWS` rows the norm, the streams' mean and the write work on column slices:
    /// a read and a write of 40 tokens are each token's own (one row, reshaped), value for value.
    #[test]
    fn a_read_of_many_rows_is_each_rows_read() {
        let dev = FlexDevice;
        let (s, h, r, t) = (4, 64, 16, 40);
        assert!(t >= SLICED_ROWS);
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
        let (mixed, w) = hc.read(x.clone());
        let (mixed, w) = (values(mixed), values(w.unwrap()));
        for tok in 0..t {
            let (one, one_w) = hc.read(x.clone().narrow(1, tok, 1));
            assert_eq!(values(one), mixed[tok * h..][..h], "token {tok}'s mix");
            assert_eq!(
                values(one_w.unwrap()),
                w[tok * s..][..s],
                "token {tok}'s weights"
            );
        }
        let (y, wt) = (
            Tensor::<Flex, 3>::random([1, t, h], Distribution::Normal(0.0, 1.0), &dev),
            Tensor::<Flex, 3>::random([1, t, s], Distribution::Normal(0.0, 1.0), &dev),
        );
        let written = values(write(x.clone(), y.clone(), wt.clone()));
        for tok in 0..t {
            let one = write(
                x.clone().narrow(1, tok, 1),
                y.clone().narrow(1, tok, 1),
                wt.clone().narrow(1, tok, 1),
            );
            assert_eq!(
                values(one),
                written[tok * s * h..][..s * h],
                "token {tok}'s write"
            );
        }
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
                let got = f64::from(mixed[tok * h + f]);
                assert!(
                    (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "mixed {tok} {f}: {got} vs {want}"
                );
            }
            for st in 0..s {
                let got = f64::from(w[tok * s + st]);
                assert!(
                    (got - wv[st]).abs() <= 1e-5,
                    "w {tok} {st}: {got} vs {}",
                    wv[st]
                );
                for f in 0..h {
                    let want = row[st * h + f] + wv[st] * yv[tok * h + f];
                    let got = f64::from(written[tok * s * h + st * h + f]);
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
