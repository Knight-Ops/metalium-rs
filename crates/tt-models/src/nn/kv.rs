//! The keys and values an eager forward pass keeps: buffers filled front to back. A traced step's are
//! [`crate::kv_cache`]'s.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

/// One layer's keys and values, `[n, kv_heads, positions, head_dim]` each.
#[derive(Clone, Debug)]
pub struct KeyValues<B: Backend> {
    pub k: Tensor<B, 4>,
    pub v: Tensor<B, 4>,
}

impl<B: Backend> KeyValues<B> {
    /// Zeros of `shape` in `dtype`, for [`write_at`] to fill front to back.
    pub(crate) fn zeros(shape: [usize; 4], dtype: DType, device: &B::Device) -> Self {
        Self {
            k: Tensor::zeros(shape, (device, dtype)),
            v: Tensor::zeros(shape, (device, dtype)),
        }
    }
}

/// `cache` with `new` at positions `start..`.
pub(crate) fn write_at<B: Backend>(
    cache: &Tensor<B, 4>,
    start: usize,
    new: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [n, heads, t, d] = new.dims();
    cache
        .clone()
        .slice_assign([0..n, 0..heads, start..start + t, 0..d], new)
}

/// `cache`'s positions `..total`.
pub(crate) fn read_to<B: Backend>(cache: &Tensor<B, 4>, total: usize) -> Tensor<B, 4> {
    let [n, heads, _, d] = cache.dims();
    cache.clone().slice([0..n, 0..heads, 0..total, 0..d])
}

/// Each key/value head repeated for its group of query heads (`repeat_interleave`).
pub fn repeat_kv<B: Backend>(x: Tensor<B, 4>, groups: usize) -> Tensor<B, 4> {
    let [n, kv, l, d] = x.dims();
    let mut heads = Vec::with_capacity(kv * groups);
    for h in 0..kv {
        let one = x.clone().slice([0..n, h..h + 1, 0..l, 0..d]);
        heads.extend((0..groups).map(|_| one.clone()));
    }
    Tensor::cat(heads, 1)
}
