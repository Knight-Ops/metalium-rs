//! The operations that are the same work for a float, an int and a bool tensor: each is words in the
//! card's memory, and these move them.
//!
//! Burn has a method a kind for each. [`moves_words`] writes a kind's functions of those names, and
//! [`moves_plain_words`] those that a float tensor, whose words may be packed, answers for itself.

use super::*;

macro_rules! moves_words {
    (
        empty: $empty:ident, swap_dims: $swap_dims:ident;
        $device:ident, $to_device:ident, $into_data:ident, $expand:ident, $flip:ident,
        $unfold:ident, $transpose:ident, $repeat_dim:ident, $slice:ident, $slice_assign:ident,
        $gather:ident, $select:ident, $scatter_add:ident, $select_add:ident $(,)?
    ) => {
        pub fn $device(tensor: &TtTensor) -> TtDevice {
            tensor.device
        }

        /// On `device`, and resident there if it keeps tensors: `Tensor::to_device` is how a caller
        /// says that a tensor lives on the card (a dataset, uploaded once).
        pub fn $to_device(tensor: TtTensor, device: &TtDevice) -> TtTensor {
            $crate::ops::to_device_resident(tensor, device)
        }

        pub fn $into_data(
            tensor: TtTensor,
        ) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
            $crate::ops::read_back(tensor)
        }

        /// A broadcast view ([`broadcast_view`]): an element-wise op reads it in place, any other
        /// consumer makes it a matrix by `expanded`'s copy.
        ///
        /// [`broadcast_view`]: crate::ops::broadcast_view
        pub fn $expand(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
            $crate::ops::broadcast_view(&tensor, &shape)
                .unwrap_or_else(|| $crate::ops::expanded(&tensor, shape, stringify!($expand)))
        }

        /// The axes reversed, by copies on the card.
        pub fn $flip(tensor: TtTensor, axes: &[usize]) -> TtTensor {
            $crate::ops::flip_native(tensor, axes, stringify!($flip))
        }

        /// Sliding windows along `dim`, the window a new last axis.
        pub fn $unfold(tensor: TtTensor, dim: usize, size: usize, step: usize) -> TtTensor {
            $crate::ops::unfold_native(tensor, dim, size, step)
        }

        /// The last two dimensions swapped.
        pub fn $transpose(tensor: TtTensor) -> TtTensor {
            match tensor.shape().num_dims() {
                n if n < 2 => tensor,
                n => $swap_dims(tensor, n - 2, n - 1),
            }
        }

        /// `times` copies along `dim`, as one `cat` (`region`).
        pub fn $repeat_dim(tensor: TtTensor, dim: usize, times: usize) -> TtTensor {
            let (device, dtype) = (tensor.device, tensor.dtype());
            $crate::ops::region::repeat_dim(tensor, dim, times, |shape| {
                $empty(shape, &device, dtype.into())
            })
        }

        /// Whole tile rows of a matrix on the card are a view of them; other slices are copied.
        pub fn $slice(tensor: TtTensor, slices: &[burn_backend::Slice]) -> TtTensor {
            $crate::ops::kinds::slice(tensor, slices, stringify!($slice))
        }

        pub fn $slice_assign(
            tensor: TtTensor,
            slices: &[burn_backend::Slice],
            value: TtTensor,
        ) -> TtTensor {
            $crate::ops::slice_assign_native(tensor, slices, value)
        }

        /// The elements at `indices` along `dim`, the indices read and checked on the card.
        pub fn $gather(dim: usize, tensor: TtTensor, indices: TtTensor) -> TtTensor {
            $crate::ops::gather_native(dim, tensor, indices)
        }

        /// The slices at `indices` along `dim`, the indices read and checked on the card.
        pub fn $select(tensor: TtTensor, dim: usize, indices: TtTensor) -> TtTensor {
            $crate::ops::select_native(tensor, dim, indices)
        }

        /// `value`'s elements added (a bool's or-ed) at `indices` along `dim`, those of one index in
        /// the axis' order.
        pub fn $scatter_add(
            dim: usize,
            tensor: TtTensor,
            indices: TtTensor,
            value: TtTensor,
        ) -> TtTensor {
            $crate::ops::scatter_add_native(dim, tensor, indices, value)
        }

        /// `value`'s slices added (a bool's or-ed) at `indices` along `dim`, in the indices' order.
        pub fn $select_add(
            tensor: TtTensor,
            dim: usize,
            indices: TtTensor,
            value: TtTensor,
        ) -> TtTensor {
            $crate::ops::select_add_native(tensor, dim, indices, value)
        }
    };
}
pub(super) use moves_words;

macro_rules! moves_plain_words {
    (
        empty: $empty:ident;
        $swap_dims:ident, $permute:ident, $reshape:ident, $cat:ident $(,)?
    ) => {
        /// A view of the matrix on the card.
        pub fn $swap_dims(tensor: TtTensor, dim1: usize, dim2: usize) -> TtTensor {
            $crate::ops::kinds::swap_dims(tensor, dim1, dim2, stringify!($swap_dims))
        }

        /// The dimensions reordered, as views of the matrix on the card.
        pub fn $permute(tensor: TtTensor, axes: &[usize]) -> TtTensor {
            $crate::ops::permute_with(tensor, axes, stringify!($permute), |t, i, j| {
                $crate::ops::resident_for_view(&t);
                $swap_dims(t, i, j)
            })
        }

        /// A view where the stored matrix is kept or strides express the shape, else a copy into the
        /// new matrix on the card.
        pub fn $reshape(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
            $crate::ops::kinds::reshape(tensor, shape)
        }

        /// One job on the card (`region`).
        pub fn $cat(tensors: Vec<TtTensor>, dim: usize) -> TtTensor {
            let (device, dtype) = (tensors[0].device, tensors[0].dtype());
            $crate::ops::region::cat(tensors, dim, |shape| $empty(shape, &device, dtype.into()))
        }
    };
}
pub(super) use moves_plain_words;

pub(super) fn slice(tensor: TtTensor, slices: &[burn_backend::Slice], op: &str) -> TtTensor {
    let made = float::row_view(&tensor, slices).or_else(|| sliced_native(&tensor, slices));
    made.unwrap_or_else(|| on_host(tensor, op, |host| host.slice(slices)))
}

pub(super) fn swap_dims(tensor: TtTensor, dim1: usize, dim2: usize, op: &str) -> TtTensor {
    let view = float::swapped_strided(&tensor, dim1, dim2);
    let view = view.or_else(|| swapped_view(&tensor, dim1, dim2));
    view.unwrap_or_else(|| on_host(tensor, op, |host| host.swap_dims(dim1, dim2)))
}

pub(super) fn reshape(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
    float::reshaped_strided(&tensor, &shape).unwrap_or_else(|| reshaped(tensor, shape))
}

/// `lay` of a tensor the card has not made, on the host's copy of it.
fn on_host(tensor: TtTensor, op: &str, lay: impl FnOnce(HostBuffer) -> HostBuffer) -> TtTensor {
    if tensor.computed_on_device() {
        fail(op, context(&tensor));
    }
    let device = tensor.device;
    TtTensor::new(lay(tensor.into_host()), device)
}
