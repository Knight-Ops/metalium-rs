//! The element-wise ops beyond `crate::kind`'s, but for the hardware's own roundings ([`SfpuOp::HardwareRound`]).

use crate::sfpu::op_kind::{BinaryOp, Comparison, ExactOp, IntOp, SfpuOp};
use crate::sfpu::round::RoundOp;

/// `1 / a`, within one ulp of the correctly rounded reciprocal
/// (`Program::recip`).
pub const RECIP: SfpuOp = SfpuOp::Recip;
/// `a / b`, within one ulp of the correctly rounded quotient.
pub const DIV: SfpuOp = SfpuOp::Binary(BinaryOp::Div);
/// `a / s`.
pub const DIV_SCALAR: SfpuOp = SfpuOp::DivScalar;
/// `e^a` (`exp_program`).
pub const EXP: SfpuOp = SfpuOp::Exp;
/// `ln a` (`log_program`).
pub const LOG: SfpuOp = SfpuOp::Log;
/// `!a` of a `Bool` tensor (`isa-coverage.md` D3).
pub const BOOL_NOT: SfpuOp = SfpuOp::BoolNot;
/// `a && b`, `Bool`.
pub const BOOL_AND: SfpuOp = SfpuOp::Binary(BinaryOp::BoolAnd);
/// `a || b`, `Bool`.
pub const BOOL_OR: SfpuOp = SfpuOp::Binary(BinaryOp::BoolOr);
/// `a != b`, `Bool`.
pub const BOOL_XOR: SfpuOp = SfpuOp::Binary(BinaryOp::BoolXor);
/// `-a`: the sign bit flipped, NaNs included (S2; 10.2c).
pub const NEG: SfpuOp = SfpuOp::Exact(ExactOp::Neg);
/// `|a|`: the sign bit cleared, NaNs included.
pub const ABS: SfpuOp = SfpuOp::Exact(ExactOp::Abs);
/// `1`, `-1`, `+0` for `a > 0`, `a < 0`, `±0`; a NaN itself.
pub const SIGN: SfpuOp = SfpuOp::Exact(ExactOp::Sign);
/// `a.clamp(scalar, scalar2)`, as `f32::clamp`: bounds neither NaN nor
/// crossed (a program is refused otherwise, as `f32::clamp` panics).
pub const CLAMP: SfpuOp = SfpuOp::Exact(ExactOp::Clamp);
/// `a.max(scalar)` as Flex's `float_clamp_min`: a NaN on either side gives
/// the other, and equal values (`±0`) give the scalar.
pub const CLAMP_MIN: SfpuOp = SfpuOp::Exact(ExactOp::ClampMin);
/// `a.min(scalar)`, as [`CLAMP_MIN`] mirrored.
pub const CLAMP_MAX: SfpuOp = SfpuOp::Exact(ExactOp::ClampMax);
/// `a >= 0 ? a : scalar * a`.
pub const LEAKY_RELU: SfpuOp = SfpuOp::Exact(ExactOp::LeakyRelu);
/// `(scalar * a + scalar2).clamp(0, 1)`, two roundings.
pub const HARD_SIGMOID: SfpuOp = SfpuOp::Exact(ExactOp::HardSigmoid);
/// IEEE comparisons, `F32` with `F32` to `Bool`: `-0 == +0`, a NaN
/// unordered (every one false but `NE`).
pub const EQ: SfpuOp = SfpuOp::Binary(BinaryOp::Compare(Comparison::Eq));
pub const NE: SfpuOp = SfpuOp::Binary(BinaryOp::Compare(Comparison::Ne));
pub const GT: SfpuOp = SfpuOp::Binary(BinaryOp::Compare(Comparison::Gt));
pub const GE: SfpuOp = SfpuOp::Binary(BinaryOp::Compare(Comparison::Ge));
pub const LT: SfpuOp = SfpuOp::Binary(BinaryOp::Compare(Comparison::Lt));
pub const LE: SfpuOp = SfpuOp::Binary(BinaryOp::Compare(Comparison::Le));
/// The same against `scalar`.
pub const EQ_S: SfpuOp = SfpuOp::Exact(ExactOp::Compare(Comparison::Eq));
pub const NE_S: SfpuOp = SfpuOp::Exact(ExactOp::Compare(Comparison::Ne));
pub const GT_S: SfpuOp = SfpuOp::Exact(ExactOp::Compare(Comparison::Gt));
pub const GE_S: SfpuOp = SfpuOp::Exact(ExactOp::Compare(Comparison::Ge));
pub const LT_S: SfpuOp = SfpuOp::Exact(ExactOp::Compare(Comparison::Lt));
pub const LE_S: SfpuOp = SfpuOp::Exact(ExactOp::Compare(Comparison::Le));
/// `F32` to `Bool`.
pub const IS_NAN: SfpuOp = SfpuOp::Exact(ExactOp::IsNan);
pub const IS_INF: SfpuOp = SfpuOp::Exact(ExactOp::IsInf);
/// `mask ? scalar : a`, `a` `F32`, `mask` `Bool` (as `B`, which may be a
/// row or a column).
pub const MASK_FILL: SfpuOp = SfpuOp::Binary(BinaryOp::MaskFill);
/// `mask ? c : a`: `F32`, `Bool`, `F32`, all one shape (ternary).
pub const MASK_WHERE: SfpuOp = SfpuOp::MaskWhere;
/// `a >= 0 ? a : b * a`, Flex's `prelu`: `LEAKY_RELU` with the slope a
/// tensor -- a row of per-channel slopes, broadcast.
pub const PRELU: SfpuOp = SfpuOp::Binary(BinaryOp::Prelu);
/// `scalar` everywhere, exact (Flex's `ones` for `powi_scalar(x, 0)`).
pub const FILL: SfpuOp = SfpuOp::Fill;
/// `sqrt(a)`, within one ulp of the correctly rounded root (S4, 10.2d).
pub const SQRT: SfpuOp = SfpuOp::Sqrt;
/// `1 / sqrt(a)`, within [`super::RSQRT_BOUND`].
pub const RSQRT: SfpuOp = SfpuOp::Rsqrt;
/// `ln(1 + a)`, within [`super::LOG1P_BOUND`].
pub const LOG1P: SfpuOp = SfpuOp::Log1p;
/// `a^b` as `powf` (`super::pow_program`), within [`super::pow_bound`].
pub const POW: SfpuOp = SfpuOp::Pow;
/// `a^s`, `s` the scalar.
pub const POW_S: SfpuOp = SfpuOp::PowScalar;
/// `a^b`, `b` an `I32` tensor (`as f32` first, as Flex's `powi`).
pub const POW_I: SfpuOp = SfpuOp::PowInt;
/// An `I32` as `F32`, `as f32`'s rounding (Flex's `int_into_float`).
pub const I32_TO_F32: SfpuOp = SfpuOp::I32ToF32;
/// Exact nonnegative integral F32 index below 2^23 to I32 bits.
pub const INDEX_TO_I32: SfpuOp = SfpuOp::IndexToI32;
// Integer and boolean selects.
// Every one moves raw 32-bit words (`Format::Int32` loads and stores): no
// float conversion ever sees a datum, so denormals and NaN payloads survive.
/// `mask ? c : a`: `I32`, `Bool`, `I32`, all one shape (ternary).
pub const INT_MASK_WHERE: SfpuOp = SfpuOp::IntMaskWhere;
/// `mask ? c : a`: `Bool`, `Bool`, `Bool`, all one shape (ternary).
pub const BOOL_MASK_WHERE: SfpuOp = SfpuOp::BoolMaskWhere;
/// `mask ? scalar : a`, `a` `I32` and `scalar` the raw 32-bit pattern
/// (`f32::from_bits`; never a float conversion). `mask` as `MASK_FILL`'s.
pub const INT_MASK_FILL: SfpuOp = SfpuOp::Binary(BinaryOp::IntMaskFill);
/// `mask ? scalar : a`, `a` `Bool` and `scalar`'s bits `0` or `1`.
pub const BOOL_MASK_FILL: SfpuOp = SfpuOp::Binary(BinaryOp::BoolMaskFill);
/// `|a|` of an `I32`, wrapping: `i32::MIN` stays `i32::MIN` (Flex's
/// `wrapping_abs`).
pub const INT_ABS: SfpuOp = SfpuOp::Exact(ExactOp::IntAbs);
/// `e^a - 1`, within [`super::EXPM1_BOUND`] (10.2e).
pub const EXPM1: SfpuOp = SfpuOp::Expm1;
/// `1 / (1 + e^-a)` in Flex's two branches, within [`super::SIGMOID_BOUND`].
pub const SIGMOID: SfpuOp = SfpuOp::Sigmoid;
/// `g * s * (1 - s)`, `s` the sigmoid's output (`A`) and `g` the gradient
/// (`B`), exact as Flex's order.
pub const SIGMOID_BACKWARD: SfpuOp = SfpuOp::SigmoidBackward;
/// `tanh a`, within [`super::TANH_BOUND`].
pub const TANH: SfpuOp = SfpuOp::Tanh;
/// `erf a`, within [`super::ERF_BOUND`].
pub const ERF: SfpuOp = SfpuOp::Erf;
/// `0.5 a (1 + erf(a/sqrt 2))` (Flex's `gelu`), within
/// [`super::GELU_BOUND`].
pub const GELU: SfpuOp = SfpuOp::Gelu;
/// `g (Phi(a) + a phi(a))` from `a` (`A`) and the gradient `g` (`B`), within
/// [`super::gelu_backward_bound`].
pub const GELU_BACKWARD: SfpuOp = SfpuOp::GeluBackward;
/// `sinh a`, within [`super::SINH_BOUND`] (`super::sinh_cosh_program`).
pub const SINH: SfpuOp = SfpuOp::Sinh;
/// `cosh a`, within [`super::COSH_BOUND`].
pub const COSH: SfpuOp = SfpuOp::Cosh;
/// `asinh a`, within [`super::ASINH_BOUND`] (`super::asinh_acosh_program`).
pub const ASINH: SfpuOp = SfpuOp::Asinh;
/// `acosh a`, within [`super::ACOSH_BOUND`].
pub const ACOSH: SfpuOp = SfpuOp::Acosh;
/// `atanh a`, within [`super::ATANH_BOUND`] (`super::atanh_program`).
pub const ATANH: SfpuOp = SfpuOp::Atanh;
/// `ln(sigmoid a)` (Flex's `log_sigmoid`), within
/// [`super::LOG_SIGMOID_BOUND`] (`super::log_sigmoid_program`).
pub const LOG_SIGMOID: SfpuOp = SfpuOp::LogSigmoid;
/// `g sigmoid(-a)` from `a` (`A`) and the gradient `g` (`B`), Flex's
/// `log_sigmoid_backward`, within [`super::SIGMOID_BOUND`] and the
/// product's rounding.
pub const LOG_SIGMOID_BACKWARD: SfpuOp = SfpuOp::LogSigmoidBackward;
/// `sin a`, within [`super::SIN_BOUND`] for every finite `a`
/// (`super::sin_cos_program`; 10.2f).
pub const SIN: SfpuOp = SfpuOp::Sin;
/// `cos a`, within [`super::COS_BOUND`].
pub const COS: SfpuOp = SfpuOp::Cos;
/// `tan a`, within [`super::TAN_BOUND`] for every finite `a`
/// (`super::tan_program`).
pub const TAN: SfpuOp = SfpuOp::Tan;
/// `atan a`, within [`super::ATAN_BOUND`] (`super::atan_program`).
pub const ATAN: SfpuOp = SfpuOp::Atan;
/// `atan2(a, b)` as `f32::atan2` (`a` the `y`), within
/// [`super::ATAN2_BOUND`] (`super::atan2_program`).
pub const ATAN2: SfpuOp = SfpuOp::Atan2;
/// `asin a`, within [`super::ASIN_BOUND`] (`super::asin_acos_program`).
pub const ASIN: SfpuOp = SfpuOp::Asin;
/// `acos a`, within [`super::ACOS_BOUND`].
pub const ACOS: SfpuOp = SfpuOp::Acos;
/// Boolean integer 0/1 to F32, exact.
pub const BOOL_TO_F32: SfpuOp = SfpuOp::BoolToF32;
/// Boolean integer 0/1 copied to a typed I32 buffer, exact.
pub const BOOL_TO_I32: SfpuOp = SfpuOp::BoolToI32;
/// `((a % b) + b) % b` in `f32`, `burn-flex`'s `float_remainder`, bit for
/// bit (`super::rem`).
pub const REM: SfpuOp = SfpuOp::Rem;
/// [`REM`] with a scalar `b` (`float_remainder_scalar`).
pub const REM_S: SfpuOp = SfpuOp::RemScalar;
pub const ROUND: SfpuOp = SfpuOp::Round(RoundOp::Even);
pub const FLOOR: SfpuOp = SfpuOp::Round(RoundOp::Floor);
pub const CEIL: SfpuOp = SfpuOp::Round(RoundOp::Ceil);
pub const TRUNC: SfpuOp = SfpuOp::Round(RoundOp::Trunc);
pub const F32_TO_I32: SfpuOp = SfpuOp::F32ToI32;
/// `2^floor(log2 |a|)`: the exponent field alone (`a & 0x7f800000`), exact. Zero and
/// denormals give `+0`; infinities and NaNs give `+inf`.
pub const POW2_FLOOR: SfpuOp = SfpuOp::Pow2Floor;
/// `2^-floor(log2 |a|)`: the exponent field `254 - e` (`0x7f000000 - (a & 0x7f800000)`), exact,
/// so `a * POW2_FLOOR_INV(a)` is in `[1, 2)`. Zero and denormals (`e = 0`) give `2^127`;
/// `e >= 254` (`|a| >= 2^127`, whose inverse is not a normal number, and infinities and
/// NaNs) saturate to `2^-126`.
pub const POW2_FLOOR_INV: SfpuOp = SfpuOp::Pow2FloorInv;
// I32 operations; scalar immediates carry raw I32 bits.
pub const INT_ADD: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Add));
pub const INT_SUB: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Sub));
pub const INT_MUL: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Mul));
pub const INT_AND: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::And));
pub const INT_OR: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Or));
pub const INT_XOR: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Xor));
pub const INT_SHL: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Shl));
pub const INT_SHR: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Shr));
pub const INT_EQ: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Eq)));
pub const INT_NE: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Ne)));
pub const INT_GT: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Gt)));
pub const INT_GE: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Ge)));
pub const INT_LT: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Lt)));
pub const INT_LE: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Compare(Comparison::Le)));
pub const INT_NOT: SfpuOp = SfpuOp::IntNot;
pub const INT_DIV: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Div));
pub const INT_REM: SfpuOp = SfpuOp::Binary(BinaryOp::Int(IntOp::Rem));
pub const INT_DIV_S: SfpuOp = SfpuOp::IntScalar(IntOp::Div);
pub const INT_REM_S: SfpuOp = SfpuOp::IntScalar(IntOp::Rem);
pub const INT_ADD_S: SfpuOp = SfpuOp::IntScalar(IntOp::Add);
pub const INT_SUB_S: SfpuOp = SfpuOp::IntScalar(IntOp::Sub);
pub const INT_MUL_S: SfpuOp = SfpuOp::IntScalar(IntOp::Mul);
pub const INT_AND_S: SfpuOp = SfpuOp::IntScalar(IntOp::And);
pub const INT_OR_S: SfpuOp = SfpuOp::IntScalar(IntOp::Or);
pub const INT_XOR_S: SfpuOp = SfpuOp::IntScalar(IntOp::Xor);
pub const INT_SHL_S: SfpuOp = SfpuOp::IntScalar(IntOp::Shl);
pub const INT_SHR_S: SfpuOp = SfpuOp::IntScalar(IntOp::Shr);
pub const INT_EQ_S: SfpuOp = SfpuOp::IntScalar(IntOp::Compare(Comparison::Eq));
pub const INT_NE_S: SfpuOp = SfpuOp::IntScalar(IntOp::Compare(Comparison::Ne));
pub const INT_GT_S: SfpuOp = SfpuOp::IntScalar(IntOp::Compare(Comparison::Gt));
pub const INT_GE_S: SfpuOp = SfpuOp::IntScalar(IntOp::Compare(Comparison::Ge));
pub const INT_LT_S: SfpuOp = SfpuOp::IntScalar(IntOp::Compare(Comparison::Lt));
pub const INT_LE_S: SfpuOp = SfpuOp::IntScalar(IntOp::Compare(Comparison::Le));
/// `relu(a + b)`: compound fused addition and ReLU in one SFPU pass.
pub const ADD_RELU: SfpuOp = SfpuOp::Binary(BinaryOp::AddRelu);
/// `x * sigmoid(x)`: Burn's `silu`, as `SIGMOID` then `MUL(x, s)` compute it, in one pass
/// (the same instructions, the sigmoid kept in a register: bit for bit the two ops).
pub const SILU: SfpuOp = SfpuOp::Silu;
/// `silu(x) * y`: `SILU` then `MUL(t, y)`, in one pass, bit for bit the three ops.
pub const SILU_MUL: SfpuOp = SfpuOp::SiluMul;
/// `exp(x - y)`: `SUB` then `EXP` in one pass, the difference kept in a register -- bit for
/// bit the two ops (every `SFPMAD` result is flushed, so the difference is never a
/// denormal the FP32 store would keep). A softmax's numerator, `y` its row's maximum as a
/// column broadcast.
pub const SUB_EXP: SfpuOp = SfpuOp::Binary(BinaryOp::SubExp);
/// `c + a * b`: `MUL` then `ADD(c, product)`, in one pass, two roundings -- bit for bit the
/// two ops (the product is an `SFPMAD` result, flushed, so its FP32 store would keep no
/// denormal). RoPE's `x cos + rotate(x) sin`, `c` the first product.
pub const MUL_ADD: SfpuOp = SfpuOp::MulAdd;
/// `mask ? fill : a * scale`, the scalars `[scale, fill]`: `MUL_SCALAR` then `MASK_FILL`, in one
/// pass -- bit for bit the two ops (the product is stored as `MUL_SCALAR` stores it, and the
/// fill as an FP32 store keeps it: a zero, a normal number or an infinity; [`code_for`](super::code_for)
/// refuses any other). An attention's scaled, masked scores, `mask` (as `MASK_FILL`'s) a row.
pub const SCALE_MASK_FILL: SfpuOp = SfpuOp::Binary(BinaryOp::ScaleMaskFill);
/// `c + (a + b)`: `ADD` then `ADD(c, sum)`, in one pass, two roundings -- bit for bit the two
/// ops (the first sum is an `SFPMAD` result, flushed, so its FP32 store would keep no
/// denormal). A row-parallel product's halves summed into the residual (`a`, `b` the two
/// cards' partials, `c` the residual: `docs/guide/multi-card.md`).
pub const ADD_ADD: SfpuOp = SfpuOp::AddAdd;
