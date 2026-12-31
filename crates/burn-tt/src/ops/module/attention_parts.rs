//! What the card's attention ops ask of their operands alike, and how their results are viewed.

use super::*;
use crate::tensor::DramRef;

/// Whether `device` runs an attention's products as its batched products' kernel does: the fast mode, at
/// the engine's own fidelity.
pub(crate) fn has_attention_kernels(device: TtDevice) -> bool {
    crate::matmul_mode::effective(device) == crate::MatmulMode::Fast
        && crate::matmul_mode::fidelity_override().is_none()
        && crate::server::supports_batched_layout(device)
}

/// The type of a KV cache that is read as it lies: F32, or BF16.
pub(super) fn kv_elem(key: &TtTensor, value: &TtTensor) -> Option<Elem> {
    match (key.dtype(), value.dtype()) {
        (DType::F32, DType::F32) => Some(Elem::F32),
        (DType::BF16, DType::BF16) => Some(Elem::BF16),
        _ => None,
    }
}

/// Whether `x` is a whole F32 matrix of `dims`, read row by row.
pub(super) fn is_plain(x: &DramRef, dims: [usize; 2]) -> bool {
    x.buffer.storage == crate::storage::StorageFormat::F32
        && !x.transposed
        && [x.buffer.rows, x.buffer.cols] == dims
}

/// The F32 buffer an op made.
pub(super) fn result_dram(
    device: TtDevice,
    (id, dims): (crate::server::BufferName, [usize; 2]),
) -> DramRef {
    device_view(device, id, dims, None, DType::F32)
        .to_dram()
        .clone()
}

/// `shape` of the F32 result `src`: where it begins, and the step of each dimension.
pub(super) fn result_view(
    src: DramRef,
    base: [usize; 2],
    strides: Vec<[usize; 2]>,
    shape: [usize; 4],
) -> TtTensor {
    let device = src.buffer.device;
    let of = crate::views::Strided { src, base, strides };
    TtTensor::view(of, Shape::new(shape), DType::F32, device)
}
