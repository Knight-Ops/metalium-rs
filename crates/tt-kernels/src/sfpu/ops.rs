//! Element-wise ops as SFPU programs (`isa-coverage.md` S1): the
//! `crate::kind` ops, bit for bit `burn-flex`'s, and `kind_sfpu`'s beyond them.
//!
//! Each program reads its operands from the kernel's rows
//! (`super::kernel::A_ROW`, `B_ROW`) and writes `OUT_ROW`. `SFPMAD` rounds to
//! nearest even and flushes denormals, as Flex's `f32` does but for those
//! (`fma_bh`, which `fma_oracle` holds to `VectorUnitMAD.md`); the
//! integer tests of `RELU` are the same predicate in `SFPGT`'s total order.
//! `step19_eltwise` holds every kind to `burn-flex`.

mod arith;
mod binary;
mod cast;
mod dispatch;
mod erf;
mod exact;
mod exp_log;
mod facts;
mod hyperbolic;
pub mod kind_sfpu;
mod power;
mod reference;
pub mod rem;
mod trig;

use crate::tensor::Elem;

use super::kernel::Operands;
use super::op_kind::{BinaryOp, ExactOp, SfpuOp};
use super::{interp, kernel};

pub use binary::is_staged;
pub(crate) use binary::{binary_constants, chain_link, divide, scale_large_divisor, staged_at};
pub(crate) use dispatch::add_code_at;
pub use dispatch::{
    code2, code_for, code_for_rows, code_for_rows_as, code_over, program, program2, program_for,
};
pub use erf::{
    erf_program, erfc_mid, erfcx64, erfcx_cheb, erfcx_clenshaw_f32, gelu_backward_bound,
    gelu_exp_program, gelu_program, piece_cheb, piece_clenshaw_f32, Fit, Piece, ASIN_FIT, ATAN_FIT,
    ERFC_BOUND, ERFC_DEG, ERFC_HI, ERFC_LO, ERFC_MID, ERFC_TAIL, ERF_BOUND, GELU_BOUND, PIECES,
};
pub use exact::exact_in_place;
pub(crate) use exact::greater_fill_in_place;
pub use exp_log::{
    exp_program, expm1_program, log1p_program, log_program, EXPM1_BOUND, EXP_BOUND, LOG1P_BOUND,
    LOG_BOUND,
};
pub(crate) use facts::{Facts, RowLimit};
pub use hyperbolic::{
    asinh_acosh_program, atanh_program, log_sigmoid_program, sigmoid_program, sinh_cosh_program,
    tanh_program, ACOSH_BOUND, ASINH_BOUND, ATANH_BOUND, COSH_BOUND, LOG_SIGMOID_BOUND,
    SIGMOID_BOUND, SINH_BOUND, TANH_BOUND,
};
pub use power::{pow_bound, pow_fix, sqrt_program, Root, RSQRT_BOUND};
pub use reference::{gelu_reference, pow_reference, reference, reference_for, reference_op};
pub use trig::{
    asin_acos_program, atan2_program, atan_program, sin_cos_program, tan_program, trig_reduce,
    ACOS_BOUND, ASIN_BOUND, ASIN_FIT_BOUND, ATAN2_BOUND, ATAN_BOUND, ATAN_FIT_BOUND, COS_BOUND,
    SIN_BOUND, TAN_BOUND,
};

/// `+inf`'s bits plus one: the first positive NaN.
const FIRST_NAN: u32 = 0x7f80_0001;

/// What `x (cmp) y` is for two FP32 values by IEEE, as Flex compares; `cmp` one of `kind_sfpu`'s `F32` comparisons, of
/// either form.
pub fn ieee_compare(cmp: u32, x: f32, y: f32) -> bool {
    match SfpuOp::try_from(cmp) {
        Ok(SfpuOp::Binary(BinaryOp::Compare(c)) | SfpuOp::Exact(ExactOp::Compare(c))) => {
            c.holds(x, y)
        }
        _ => panic!("{cmp:#x} is no comparison of two F32s"),
    }
}

/// An op's element types: one per operand, and its output's.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Sig {
    pub inputs: &'static [Elem],
    pub out: Elem,
}

/// What `kind` computes on and what it produces (`crate::tensor::Elem`). The
/// session refuses any other operand (`TensorError::Elem`).
pub fn elems(kind: u32) -> Sig {
    match SfpuOp::try_from(kind) {
        Ok(op) => op.facts().sig,
        // No operation: whoever asks finds that out from `operands`.
        Err(_) => Sig {
            inputs: &[Elem::F32, Elem::F32],
            out: Elem::F32,
        },
    }
}

/// Whether `kind` gives the host's bits exactly or an approximation held to a
/// derived bound -- which decides whether burn-tt's exact mode may run it on
/// the device.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Accuracy {
    /// Flex's bits, every input.
    Exact,
    /// Within a derived bound: `Program::recip`'s ulp, `EXP_BOUND`, ...
    Approximate,
}

/// [`Accuracy`] of `kind`.
pub fn accuracy(kind: u32) -> Accuracy {
    SfpuOp::try_from(kind).map_or(Accuracy::Exact, |op| op.facts().accuracy)
}

/// What operands `kind` takes, if the SFPU has it.
pub fn operands(kind: u32) -> Option<Operands> {
    SfpuOp::try_from(kind).ok().map(SfpuOp::operands)
}

impl SfpuOp {
    /// What operands it takes.
    pub fn operands(self) -> Operands {
        match (self, self.facts().sig.inputs.len()) {
            (SfpuOp::AddRow, _) => Operands::RowBroadcast,
            (_, 1) => Operands::Unary,
            (_, 2) => Operands::Binary,
            _ => Operands::Ternary,
        }
    }
}

/// The operation of two tensors that computes `kind`, an operation with a number built in, bit for bit
/// where every datum of its second operand is that number (`tests::number`). `None` where the
/// number has to stay in `kind`'s program.
pub fn with_number_read(kind: u32) -> Option<u32> {
    let read = match SfpuOp::try_from(kind).ok()? {
        SfpuOp::AddScalar => BinaryOp::Add,
        SfpuOp::MulScalar => BinaryOp::Mul,
        SfpuOp::DivScalar => BinaryOp::Div,
        _ => return None,
    };
    Some(SfpuOp::Binary(read).number())
}

/// How a binary op's second operand meets the first.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Broadcast {
    /// The same shape.
    None,
    /// `[1, cols]`: its one row added (or subtracted, ...) to every row.
    Row,
    /// `[rows, 1]`: its one column to every column.
    Col,
    /// `[R, cols]`, `R` a multiple of 32 that divides `A`'s rows: its rows repeated down `A`'s (a
    /// grouped-query mask over each key/value head's scores). The program is the same-shape one:
    /// only which of `B`'s tiles is read beside each of `A`'s changes
    /// (`tensor::sfpu_eltwise_blocks`).
    Block,
}

/// The kinds that take a broadcast second operand.
pub fn broadcasts(kind: u32) -> bool {
    SfpuOp::try_from(kind).is_ok_and(|op| op.facts().broadcasts)
}

/// The most rows below a whole tile that a lanewise kind with a long program is built for.
pub const LONG_ROWS: u32 = 8;

/// Whether `kind`'s program is built for tiles of `rows` rows ([`code_for_rows`]): fewer than 32, and as many as its
/// kind computes apart from the others.
pub fn row_limited_at(kind: u32, rows: u32) -> bool {
    SfpuOp::try_from(kind).is_ok_and(|op| op.row_limited_at(rows))
}

#[cfg(test)]
mod tests;
