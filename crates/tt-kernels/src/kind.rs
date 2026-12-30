//! What an element-wise op computes: the operations of one float instruction or two, as `tensor::Eltwise` carries
//! them, computed on the SFPU (`crate::sfpu::ops`), bit for bit `burn-flex`'s. `kind_sfpu` there has the others.

use crate::sfpu::op_kind::{BinaryOp, SfpuOp};

/// `a + b`.
pub const ADD: SfpuOp = SfpuOp::Binary(BinaryOp::Add);
/// `a - b`.
pub const SUB: SfpuOp = SfpuOp::Binary(BinaryOp::Sub);
/// `a * b`.
pub const MUL: SfpuOp = SfpuOp::Binary(BinaryOp::Mul);
/// `a * s`.
pub const MUL_SCALAR: SfpuOp = SfpuOp::MulScalar;
/// `max(a, 0)`, as `burn-flex` has it.
pub const RELU: SfpuOp = SfpuOp::Relu;
/// `a > 0 ? b : 0`: `a` the forward output, `b` the gradient.
pub const RELU_BACKWARD: SfpuOp = SfpuOp::ReluBackward;
/// `a[r, c] + b[0, c]`: [`ADD`] with `b` one row, broadcast down `a`.
pub const ADD_ROW: SfpuOp = SfpuOp::AddRow;
/// `a + s`. `a - s` is this with `-s`, bit for bit in IEEE arithmetic.
pub const ADD_SCALAR: SfpuOp = SfpuOp::AddScalar;
