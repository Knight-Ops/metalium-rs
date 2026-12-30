//! Device sort family: `sort`, `sort_with_indices`, `argsort` and `argtopk` of `F32` and `I32`
//! tensors along any axis run as one SFPU program (`tt_kernels::sfpu::sort`),
//! stable and deterministic: ties break by ascending original index, in either
//! direction, and `F32` follows `f32::total_cmp` (NaNs of both signs, `-0 < +0`).
//! Burn's own sorts are unstable `total_cmp` sorts, so the results agree with
//! Burn wherever Burn's order is determined and pick the one stable order where
//! it is not. Nothing is read back: the axis is laid out on the card by native
//! repacks (host-built addresses only) and the results are repacked into the
//! output shapes. `topk` follows through Burn's default (`sort` then `select`).
//!
//! The axis length is bounded (`tt_kernels::sfpu::sort::max_axis`): longer axes
//! fail explicitly, naming the operation and the input.

use super::*;
use crate::server::Elem;
use crate::unsupported::{context, fail};
use crate::views::Strided;
use burn_backend::{DType, IntDType, TensorMetadata};
use core::primitive::bool;
use tt_kernels::sfpu::sort::{self as device_sort, plane_coord, plane_dims, plane_element, Spec};

/// What one sort call is about: the input's axis in problems and positions.
struct Geometry {
    shape: Vec<usize>,
    dim: usize,
    n: usize,
    problems: usize,
}

impl Geometry {
    /// `shape` with the axis length replaced.
    fn with_axis(&self, n: usize) -> Vec<usize> {
        let mut s = self.shape.clone();
        s[self.dim] = n;
        s
    }
}

/// The problems an axis splits a tensor into: every combination of the
/// other coordinates, row-major.
fn problems(shape: &[usize], dim: usize) -> usize {
    shape
        .iter()
        .enumerate()
        .filter(|&(k, _)| k != dim)
        .map(|(_, &d)| d)
        .product()
}

/// Refuse what the device sort cannot do, naming the operation and the
/// input, then describe the axis.
fn geometry(
    op: &str,
    tensor: &TtTensor,
    dim: usize,
    elem: DType,
    indices: bool,
    ask: Ask,
) -> Geometry {
    let shape = tensor.shape().to_vec();
    let refuse = |why: String| -> ! {
        fail(
            op,
            format_args!("{why}: {}, dim={dim}, {ask}", context(tensor)),
        )
    };
    if tensor.dtype() != elem {
        refuse(format!("the device sort takes {elem:?} elements only"));
    }
    if shape.is_empty() || dim >= shape.len() {
        refuse("axis out of range".into());
    }
    if shape.contains(&0) {
        refuse("empty tensors have nothing to sort".into());
    }
    if !tensor.is_storable() || !crate::server::supports_dram(tensor.device) {
        refuse("the tensor cannot be held on this device".into());
    }
    let n = shape[dim];
    let max = device_sort::max_axis(indices);
    if n > max {
        refuse(format!(
            "axis length {n} exceeds the device sort's limit of {max}{}",
            if indices { " with indices" } else { "" }
        ));
    }
    Geometry {
        problems: problems(&shape, dim),
        shape,
        dim,
        n,
    }
}

/// Flat row-major position of the problem `q`'s first element (axis
/// coordinate zero), and the flat stride of the axis.
fn flat_bases(g: &Geometry) -> (Vec<usize>, usize) {
    let rank = g.shape.len();
    let mut stride = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        stride[k] = stride[k + 1] * g.shape[k + 1];
    }
    let bases = (0..g.problems)
        .map(|q| {
            let mut rest = q;
            let mut flat = 0;
            for k in (0..rank).rev() {
                if k == g.dim {
                    continue;
                }
                flat += (rest % g.shape[k]) * stride[k];
                rest /= g.shape[k];
            }
            flat
        })
        .collect();
    (bases, stride[g.dim])
}

/// The axis laid out as planes on the device: a native repack whose only
/// host work is address metadata. Padding positions and lanes copy an
/// arbitrary element; the kernel never reads them as data.
fn to_planes(tensor: &TtTensor, g: &Geometry) -> TtTensor {
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| Strided::of(tensor.to_dram(), &g.shape));
    let [rows, cols] = plane_dims(g.problems, g.n);
    let (bases, stride) = flat_bases(g);
    let filler = view.at(&g.shape, 0);
    let mut sources = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let (q, e) = plane_element([r, c]);
            sources.push(if q < g.problems && e < g.n {
                view.at(&g.shape, bases[q] + e * stride)
            } else {
                filler
            });
        }
    }
    let (id, dims) =
        crate::server::repack(tensor.device, view.src.buffer.id, sources, [rows, cols]);
    device_view(tensor.device, id, dims, None, tensor.dtype())
}

/// The first `m` positions of every problem of `planes`, as a tensor of
/// the input's shape with the axis `m` long.
fn from_planes(planes: &TtTensor, g: &Geometry, m: usize, dtype: DType) -> TtTensor {
    let shape = g.with_axis(m);
    let rank = shape.len();
    let dims = crate::tensor::stored_dims(&shape).expect("nonempty output shape");
    let numel: usize = shape.iter().product();
    let mut sources = Vec::with_capacity(numel);
    for flat in 0..numel {
        let mut rest = flat;
        let (mut q, mut stride_q, mut e) = (0, 1, 0);
        for k in (0..rank).rev() {
            let i = rest % shape[k];
            rest /= shape[k];
            if k == g.dim {
                e = i;
            } else {
                q += i * stride_q;
                stride_q *= shape[k];
            }
        }
        sources.push(plane_coord(q, e));
    }
    let source = plain_dram(planes);
    let (id, dims) = crate::server::repack(planes.device, source.buffer.id, sources, dims);
    device_result_shaped(
        planes.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        dtype,
    )
}

/// What a sort is asked for: every element in an order, or the largest `k`, largest first.
#[derive(Clone, Copy)]
enum Ask {
    Whole { descending: bool },
    Largest(usize),
}

impl core::fmt::Display for Ask {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Whole { descending } => write!(f, "descending={descending}"),
            Self::Largest(k) => write!(f, "k={k}"),
        }
    }
}

/// The planes of a sort's keys and, if they were asked for, of the original indices, `len` of each
/// problem's positions the ones asked for.
struct Sorted {
    g: Geometry,
    len: usize,
    keys: TtTensor,
    indices: Option<TtTensor>,
}

/// Every problem of `tensor` along `dim` sorted on the card for the operation `op`, which a refusal
/// names.
fn sort(tensor: &TtTensor, dim: usize, elem: Elem, ask: Ask, indices: bool, op: &str) -> Sorted {
    let dtype = match elem {
        Elem::I32 => DType::I32,
        _ => DType::F32,
    };
    let g = geometry(op, tensor, dim, dtype, indices, ask);
    let (descending, len) = match ask {
        Ask::Whole { descending } => (descending, g.n),
        Ask::Largest(k) => (true, k),
    };
    if len == 0 || len > g.n {
        let why = format_args!("k={len} outside 1..={}: {}", g.n, context(tensor));
        fail(op, why);
    }
    let spec = Spec {
        elem,
        n: g.n,
        descending,
        indices,
    };
    let planes = to_planes(tensor, &g);
    let dims = planes.stored().expect("planes are a matrix");
    let made = crate::server::sort_planes(tensor.device, planes.to_dram().buffer.id, spec, dims);
    let view = |(id, dims), dtype| device_view(tensor.device, id, dims, None, dtype);
    Sorted {
        keys: view(made.keys, dtype),
        indices: made.indices.map(|made| view(made, DType::I32)),
        g,
        len,
    }
}

impl Sorted {
    fn values(&self) -> TtTensor {
        from_planes(&self.keys, &self.g, self.len, self.keys.dtype())
    }

    fn index_tensor(&self) -> TtTensor {
        let indices = self.indices.as_ref().expect("sorted with indices");
        from_planes(indices, &self.g, self.len, DType::I32)
    }
}

/// Indices are `I32` on this device.
fn require_i32(op: &str, tensor: &TtTensor, dtype: IntDType) {
    if dtype != IntDType::I32 {
        fail(
            op,
            format_args!(
                "index dtype {dtype:?} (the device produces I32): {}",
                context(tensor)
            ),
        );
    }
}

/// `total_cmp` order, ascending or descending, ties by original index.
pub fn float_sort(tensor: TtTensor, dim: usize, descending: bool) -> TtTensor {
    let ask = Ask::Whole { descending };
    sort(&tensor, dim, Elem::F32, ask, false, "float_sort").values()
}

/// The sorted values and the original index of each.
pub fn float_sort_with_indices(
    tensor: TtTensor,
    dim: usize,
    descending: bool,
    indices_dtype: IntDType,
) -> (TtTensor, TtTensor) {
    let (ask, op) = (Ask::Whole { descending }, "float_sort_with_indices");
    require_i32(op, &tensor, indices_dtype);
    let sorted = sort(&tensor, dim, Elem::F32, ask, true, op);
    (sorted.values(), sorted.index_tensor())
}

/// The original index of each sorted element.
pub fn float_argsort(
    tensor: TtTensor,
    dim: usize,
    descending: bool,
    out_dtype: IntDType,
) -> TtTensor {
    require_i32("float_argsort", &tensor, out_dtype);
    let ask = Ask::Whole { descending };
    sort(&tensor, dim, Elem::F32, ask, true, "float_argsort").index_tensor()
}

/// The `k` largest values, largest first: the first `k` of the descending
/// sort, with no host-built index tensor to select by (Burn's default
/// would upload an `arange`).
pub fn float_topk(tensor: TtTensor, dim: usize, k: usize) -> TtTensor {
    let ask = Ask::Largest(k);
    sort(&tensor, dim, Elem::F32, ask, false, "float_topk").values()
}

/// The indices of the `k` largest elements, largest first (ties by
/// original index): the first `k` of the descending argsort.
pub fn float_argtopk(tensor: TtTensor, dim: usize, k: usize, out_dtype: IntDType) -> TtTensor {
    let op = "float_argtopk";
    require_i32(op, &tensor, out_dtype);
    sort(&tensor, dim, Elem::F32, Ask::Largest(k), true, op).index_tensor()
}

/// Two's-complement order, ties by original index.
pub fn int_sort(tensor: TtTensor, dim: usize, descending: bool) -> TtTensor {
    let ask = Ask::Whole { descending };
    sort(&tensor, dim, Elem::I32, ask, false, "int_sort").values()
}

pub fn int_sort_with_indices(
    tensor: TtTensor,
    dim: usize,
    descending: bool,
) -> (TtTensor, TtTensor) {
    let (ask, op) = (Ask::Whole { descending }, "int_sort_with_indices");
    let sorted = sort(&tensor, dim, Elem::I32, ask, true, op);
    (sorted.values(), sorted.index_tensor())
}

pub fn int_argsort(tensor: TtTensor, dim: usize, descending: bool) -> TtTensor {
    let ask = Ask::Whole { descending };
    sort(&tensor, dim, Elem::I32, ask, true, "int_argsort").index_tensor()
}

/// The `k` largest values, largest first.
pub fn int_topk(tensor: TtTensor, dim: usize, k: usize) -> TtTensor {
    let ask = Ask::Largest(k);
    sort(&tensor, dim, Elem::I32, ask, false, "int_topk").values()
}

/// The indices of the `k` largest elements, largest first.
pub fn int_argtopk(tensor: TtTensor, dim: usize, k: usize) -> TtTensor {
    let ask = Ask::Largest(k);
    sort(&tensor, dim, Elem::I32, ask, true, "int_argtopk").index_tensor()
}
