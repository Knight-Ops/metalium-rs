//! The backends whose tensors are the card's own ([`NativeBackend`]): what a caller that traces, or keeps a tensor on
//! the card, is generic over.

use burn_backend::Backend;

use crate::{TtBackend, TtDevice, TtTensor};

/// [`TtBackend`], and [`Tt`](crate::Tt) over it, whose tensors resolve to the device's.
///
/// On `Tt` each of these waits for the fusion thread. Reading a tensor runs what its stream holds first, so inside
/// a capture the trace has the ops up to it.
pub trait NativeBackend: Backend<Device = TtDevice> {
    /// The device tensor of a float primitive.
    fn float_native(tensor: Self::FloatTensorPrimitive) -> TtTensor;
    /// The device tensor of an int primitive.
    fn int_native(tensor: Self::IntTensorPrimitive) -> TtTensor;
    /// A float device tensor as this backend's.
    fn float_from_native(tensor: TtTensor) -> Self::FloatTensorPrimitive;
    /// An int device tensor as this backend's.
    fn int_from_native(tensor: TtTensor) -> Self::IntTensorPrimitive;
}

impl NativeBackend for TtBackend {
    fn float_native(tensor: TtTensor) -> TtTensor {
        tensor
    }
    fn int_native(tensor: TtTensor) -> TtTensor {
        tensor
    }
    fn float_from_native(tensor: TtTensor) -> TtTensor {
        tensor
    }
    fn int_from_native(tensor: TtTensor) -> TtTensor {
        tensor
    }
}

#[cfg(feature = "fusion")]
impl NativeBackend for crate::Tt {
    fn float_native(tensor: Self::FloatTensorPrimitive) -> TtTensor {
        crate::fusion::resolve_float_tensor(&tensor)
    }
    fn int_native(tensor: Self::IntTensorPrimitive) -> TtTensor {
        crate::fusion::resolve_int_tensor(&tensor)
    }
    fn float_from_native(tensor: TtTensor) -> Self::FloatTensorPrimitive {
        crate::fusion::register_float_tensor(tensor)
    }
    fn int_from_native(tensor: TtTensor) -> Self::IntTensorPrimitive {
        crate::fusion::register_int_tensor(tensor)
    }
}
