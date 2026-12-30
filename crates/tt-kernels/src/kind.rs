//! What an element-wise op computes: the op IDs `tensor::Eltwise` carries,
//! computed on the SFPU (`crate::sfpu::ops`), bit for bit `burn-flex`'s.
//! `kind_sfpu` there numbers the ops beyond these.
//!
//! 8, 9 and 10 name no element-wise op.

/// `a + b`.
pub const ADD: u32 = 1;
/// `a - b`.
pub const SUB: u32 = 2;
/// `a * b`.
pub const MUL: u32 = 3;
/// `a * s`.
pub const MUL_SCALAR: u32 = 4;
/// `max(a, 0)`, as `burn-flex` has it.
pub const RELU: u32 = 5;
/// `a > 0 ? b : 0`: `a` the forward output, `b` the gradient.
pub const RELU_BACKWARD: u32 = 6;
/// `a[r, c] + b[0, c]`: [`ADD`] with `b` one row, broadcast down `a`.
pub const ADD_ROW: u32 = 7;
/// `a + s`. `a - s` is this with `-s`, bit for bit in IEEE arithmetic.
pub const ADD_SCALAR: u32 = 11;
/// The last of these; `crate::sfpu::ops::kind_sfpu` numbers from above it.
pub const LAST: u32 = ADD_SCALAR;
