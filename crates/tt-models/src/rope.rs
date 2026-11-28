//! Rotary position embeddings (RoPE) in the rotate-half layout, for any model that uses them.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};

/// Rotary tables for a run of positions: `[1, 1, t, head_dim]` each. `sin` holds its first half
/// negated, the sign `rotate_half` would put on `x`'s second half ([`Rope::apply`]).
#[derive(Clone, Debug)]
pub struct Rope<B: Backend> {
    cos: Tensor<B, 4>,
    sin: Tensor<B, 4>,
}

impl<B: Backend> Rope<B> {
    /// `angle = position * theta^(-2i / head_dim)`, the first half of the row repeated as the
    /// second (the rotate-half layout), `sin`'s first half negated. The positions and the
    /// frequencies are host data that the shapes fix; the products and the `sin` and `cos` run on
    /// the device.
    pub fn new(
        start: usize,
        t: usize,
        head_dim: usize,
        theta: f64,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        Self::with_frequencies(
            start,
            t,
            &frequencies(head_dim, head_dim / 2, theta),
            dtype,
            device,
        )
    }

    /// [`Rope::new`] with each rotated pair's frequency given: `freqs[i]` turns dimensions `i` and
    /// `i + head_dim / 2`, `head_dim` being twice `freqs.len()`. A zero frequency leaves its pair
    /// as it is (`cos 0 = 1`, `sin 0 = 0`), which is how a partial rotation laid over the whole
    /// head is written (Gemma 4's "proportional" embedding, [`frequencies`]).
    pub fn with_frequencies(
        start: usize,
        t: usize,
        freqs: &[f32],
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        let half = freqs.len();
        let head_dim = 2 * half;
        let positions: Vec<f32> = (start..start + t).map(|p| p as f32).collect();
        let pos = Tensor::<B, 2>::from_data(TensorData::new(positions, [t, 1]), device);
        let freq = Tensor::<B, 2>::from_data(TensorData::new(freqs.to_vec(), [1, half]), device);
        let angles = pos * freq;
        let sin = angles.clone().sin();
        let sin = Tensor::cat(vec![sin.clone().neg(), sin], 1).reshape([1, 1, t, head_dim]);
        let angles = Tensor::cat(vec![angles.clone(), angles], 1).reshape([1, 1, t, head_dim]);
        Self {
            cos: angles.cos().cast(dtype),
            sin: sin.cast(dtype),
        }
    }

    /// Tables from each position's angles, `angles[p half + i]` turning pair `i` (dimensions `i`
    /// and `i + half`) of position `p`: for an embedding whose angle is not one position times one
    /// frequency, such as one over several axes (an image's rows and columns). The angles are host
    /// data; the `sin` and `cos` run on the device.
    pub fn from_angles(
        angles: Vec<f32>,
        t: usize,
        half: usize,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        assert_eq!(angles.len(), t * half, "{t} positions of {half} pairs");
        let angles = Tensor::<B, 2>::from_data(TensorData::new(angles, [t, half]), device);
        let sin = angles.clone().sin();
        let sin = Tensor::cat(vec![sin.clone().neg(), sin], 1).reshape([1, 1, t, 2 * half]);
        let angles = Tensor::cat(vec![angles.clone(), angles], 1).reshape([1, 1, t, 2 * half]);
        Self {
            cos: angles.cos().cast(dtype),
            sin: sin.cast(dtype),
        }
    }

    /// The tables of positions `from..to` of these.
    pub fn rows(&self, from: usize, to: usize) -> Self {
        let [a, b, _, d] = self.cos.dims();
        Self {
            cos: self.cos.clone().slice([0..a, 0..b, from..to, 0..d]),
            sin: self.sin.clone().slice([0..a, 0..b, from..to, 0..d]),
        }
    }

    /// The tables for every position below `max_len`: what [`Rope::at`] selects a position's row
    /// from. Each row is [`Rope::new`]'s for that position, the same products in the same order.
    pub fn table(
        max_len: usize,
        head_dim: usize,
        theta: f64,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        Self::new(0, max_len, head_dim, theta, dtype, device)
    }

    /// The rows of a [`Rope::table`] at `positions` (`[n]`, on the device): a row select, so a
    /// traced step replays it with new positions.
    pub fn at(&self, positions: Tensor<B, 1, Int>) -> Self {
        let [_, _, max_len, d] = self.cos.dims();
        let [n] = positions.dims();
        let row = |t: &Tensor<B, 4>| {
            t.clone()
                .reshape([max_len, d])
                .select(0, positions.clone())
                .reshape([1, 1, n, d])
        };
        Self {
            cos: row(&self.cos),
            sin: row(&self.sin),
        }
    }

    /// The rows of a [`Rope::table`] at `positions` (`[n]`, on the device), one a sequence:
    /// `[n, 1, 1, head_dim]`, sequence `b`'s at `positions[b]`, for `x` of `[n, heads, 1,
    /// head_dim]` (a batched decode step, `docs/plans/batched-decode.md`). Each row is
    /// [`Rope::at`]'s for its position. Laid out as `x`'s heads are, sequence `b`'s table is `x`'s
    /// row `b`, so the backend's native op takes the batch (`burn_tt::rope`) where one row
    /// broadcast down `n` would be composed.
    pub fn each(&self, positions: Tensor<B, 1, Int>) -> Self {
        let [_, _, max_len, d] = self.cos.dims();
        let [n] = positions.dims();
        let row = |t: &Tensor<B, 4>| {
            t.clone()
                .reshape([max_len, d])
                .select(0, positions.clone())
                .reshape([n, 1, 1, d])
        };
        Self {
            cos: row(&self.cos),
            sin: row(&self.sin),
        }
    }

    /// The tables, `cos` and `sin` (`sin`'s first half negated).
    pub fn tables(&self) -> (Tensor<B, 4>, Tensor<B, 4>) {
        (self.cos.clone(), self.sin.clone())
    }

    /// `x` (`[n, heads, t, head_dim]`) rotated: `x cos + rotate_half(x) sin`. On the card one op
    /// where it can be (`burn_tt::rope`, bit for bit this composition), else the composition.
    pub fn apply(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        if let Some(y) = burn_tt::rope(&x, &self.cos, &self.sin) {
            return y;
        }
        self.composed(x)
    }

    /// [`Self::apply`] with its result in `dtype`: rounded once where it is made where the backend
    /// can (`burn_tt::rope_as`: a BF16 KV cache's keys with no cast op after), else the result cast.
    /// Bit for bit `self.apply(x).cast(dtype)`.
    pub fn apply_as(&self, x: Tensor<B, 4>, dtype: burn::tensor::DType) -> Tensor<B, 4> {
        if let Some(y) = burn_tt::rope_as(&x, &self.cos, &self.sin, dtype) {
            return y;
        }
        let y = self.apply(x);
        if y.dtype() == dtype {
            y
        } else {
            y.cast(dtype)
        }
    }

    fn composed(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let [n, h, t, d] = x.dims();
        let half = d / 2;
        let x1 = x.clone().slice([0..n, 0..h, 0..t, 0..half]);
        let x2 = x.clone().slice([0..n, 0..h, 0..t, half..d]);
        // `rotate_half(x) * sin`, `cat(-x2, x1) * [s, s]`, as `cat(x2, x1) * [-s, s]`: the same bits
        // (a product's sign is its operands' product, its magnitude theirs), without the
        // negation an application.
        let swapped = Tensor::cat(vec![x2, x1], 3);
        x * self.cos.clone() + swapped * self.sin.clone()
    }
}

/// The rotary frequencies of a head of `head_dim` whose first `rotated` pairs turn:
/// `theta^(-2i / head_dim)` for `i < rotated`, zero after. `rotated = head_dim / 2` is the ordinary
/// embedding; fewer is a partial rotation spread over the whole head, the exponent's denominator
/// still the head's width (`transformers`' "proportional" RoPE).
pub fn frequencies(head_dim: usize, rotated: usize, theta: f64) -> Vec<f32> {
    assert!(
        head_dim % 2 == 0 && rotated <= head_dim / 2,
        "{rotated} rotated pairs of a head of {head_dim}"
    );
    (0..head_dim / 2)
        .map(|i| {
            if i < rotated {
                theta.powf(-(2.0 * i as f64) / head_dim as f64) as f32
            } else {
                0.0
            }
        })
        .collect()
}
