//! From an operation to its whole-tile program: what the kernels, the sessions and the fusers ask for.

use tt_isa::isa::Instruction;

use crate::code::Code;

use super::super::kernel::{Operands, A_ROW, B_ROW, OUT_ROW, SPILL_ROW};
use super::super::op_kind::{BinaryOp, SfpuOp};
use super::super::{approx, integer, Format, LReg, Program, Scope};
use super::binary::{self, binary_body};
use super::erf::{erf_program, gelu_exp_program, gelu_program};
use super::exp_log::{exp_program, expm1_program, log1p_program, log_program};
use super::hyperbolic::{
    asinh_acosh_program, atanh_program, log_sigmoid_program, sigmoid_program, sinh_cosh_program,
    tanh_program, AreaHyperbolic, Hyperbolic,
};
use super::power::{pow_program, sqrt_program, PowY, Root};
use super::rem::{self, Divisor, Variant};
use super::trig::{
    asin_acos_program, atan2_program, atan_program, sin_cos_program, tan_program, ArcCircular,
    Circular,
};
use super::{arith, cast, exact, row_limited_at, Broadcast};

/// [`code_for`] of the datums `scope` holds, of all its rows where `kind` is not built for so few ([`row_limited_at`]):
/// the others of the output tile are left as `Dst` held them.
pub fn code_over(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    scope: Scope,
) -> Option<(Operands, Code)> {
    let op = SfpuOp::try_from(kind).ok()?;
    let scope = if op.row_limited_at(scope.row_count()) {
        scope
    } else {
        scope.all_rows()
    };
    op.code(scalars, bcast, scope)
}

/// What of a tile `kind`'s program computes where only its first `rows` tensor rows are read.
fn rows_of(kind: u32, rows: u32) -> Scope {
    if row_limited_at(kind, rows) {
        Scope::rows(rows)
    } else {
        Scope::TILE
    }
}

/// [`code_for`] for tiles of which only the first `rows` tensor rows are computed: the other rows of the output tile
/// are left as `Dst` held them. Where not [`row_limited_at`] (32 rows, other kinds), [`code_for`].
pub fn code_for_rows(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    rows: u32,
) -> Option<(Operands, Code)> {
    code_over(kind, scalars, bcast, rows_of(kind, rows))
}

/// [`code_for_rows`], its result then rounded to BF16 in place where `quantized`
/// (`bf16::quantize_code` over `OUT_ROW`'s tile, for the same rows): a BF16 run's math
/// (`sfpu::kernel::Formats`; roadmap W1, native BF16 arithmetic).
pub fn code_for_rows_as(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    rows: u32,
    quantized: bool,
) -> Option<(Operands, Code)> {
    let scope = rows_of(kind, rows);
    let (operands, code) = code_over(kind, scalars, bcast, scope)?;
    let code = if quantized {
        code.then(crate::bf16::quantize_code(OUT_ROW, scope))
    } else {
        code
    };
    Some((operands, code))
}

/// `kind::ADD`'s program with its operands at `Dst` rows `a_at` and `b_at` and its sum stored at
/// `out_at` (each a tile's 64 rows): the instructions [`code_for`] gives `kind::ADD` with no
/// broadcast, the same loads, add and store, only their rows moved (`out_at` may be `a_at`: each
/// row group is loaded before it is stored). The add of the fused MoE combine
/// (`tensor::combine_dense_jobs`), which must be the element-wise `float_add` bit for bit
/// (`add_at_is_code_for_add`).
pub(crate) fn add_code_at(a_at: u32, b_at: u32, out_at: u32) -> Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        binary_body(p, BinaryOp::Add, a_at + o, b_at + o, out_at + o)
    });
    p.finish_code()
}

/// [`code_for`]'s instructions, every loop written out.
pub fn program_for(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
) -> Option<(Operands, Vec<Instruction>)> {
    code_for(kind, scalars, bcast).map(|(o, c)| (o, c.expand()))
}

/// The program for `kind` with its second operand broadcast as `bcast`, and
/// what operands it takes, as a role's slot holds it: its long row loops stored
/// once, the runner's block repeats beside them (`crate::code`). `None` where there is none.
/// A row broadcast reads the row's two faces from where the kernel lays them, which depends on the
/// row group, so its loop is unrolled; a column broadcast first copies column 0
/// of `B`'s tile, as it was read, into every column ([`Program::broadcast_col0`],
/// the tile `READ_BROADCAST_COL` would have made), then runs the plain binary
/// program.
pub fn code_for(kind: u32, scalars: [f32; 2], bcast: Broadcast) -> Option<(Operands, Code)> {
    code_over(kind, scalars, bcast, Scope::TILE)
}

/// The program for `kind` (with its scalar), and what operands it takes, or
/// `None` for a kind with no SFPU program. `ADD_ROW` is `ADD` with a row
/// broadcast ([`program_for`]).
pub fn program(kind: u32, scalar: f32) -> Option<(Operands, Vec<Instruction>)> {
    program2(kind, [scalar, 0.0])
}

/// [`program`] for a kind with two scalars (`kind_sfpu::CLAMP`,
/// `kind_sfpu::HARD_SIGMOID`).
pub fn program2(kind: u32, scalars: [f32; 2]) -> Option<(Operands, Vec<Instruction>)> {
    code2(kind, scalars).map(|(o, c)| (o, c.expand()))
}

/// [`program2`] as a role's slot holds it ([`code_for`]).
pub fn code2(kind: u32, scalars: [f32; 2]) -> Option<(Operands, Code)> {
    code_for(kind, scalars, Broadcast::None)
}

/// A program of one row loop: `lanes` from the operand's datum in `L0` to the result in `L7`, both moved as `fmt`. It
/// is handed the row group's offset, to add to [`SPILL_ROW`] or a second operand's row.
fn lanewise(scope: Scope, fmt: Format, lanes: impl Fn(&mut Program, u32)) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, fmt, A_ROW + o);
        lanes(p, o);
        p.store(LReg::L7, fmt, OUT_ROW + o);
    });
    p.finish_code()
}

/// `powf(x, y)`, `y` from where it says.
fn pow(y: PowY, scope: Scope) -> Code {
    let mut p = Program::over(scope);
    p.for_each_row_group(64, |p, o| {
        pow_program(p, A_ROW + o, y.at(o));
        p.store(LReg::L7, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

impl SfpuOp {
    /// Its program for what `scope` holds of a tile, its second operand broadcast as `bcast`, and what operands that
    /// takes ([`code_for`]).
    pub(crate) fn code(
        self,
        scalars: [f32; 2],
        bcast: Broadcast,
        scope: Scope,
    ) -> Option<(Operands, Code)> {
        if bcast != Broadcast::None && !self.facts().broadcasts {
            return None;
        }
        match (bcast, self) {
            (Broadcast::None | Broadcast::Block, _) => {
                Some((self.operands(), self.of_one_shape(scalars, scope)?))
            }
            (Broadcast::Col, _) => {
                let mut p = Program::over(scope).unrolled();
                p.broadcast_col0(B_ROW);
                let code = p.finish_code().then(self.of_one_shape(scalars, scope)?);
                Some((Operands::ColBroadcast, code))
            }
            (Broadcast::Row, SfpuOp::Binary(op)) => {
                let code = binary::code_with_row(op, scalars, scope)?;
                Some((Operands::RowBroadcast, code))
            }
            // A chain's links are same-shape programs: a column is copied out first, a row is not.
            (Broadcast::Row, _) => None,
        }
    }

    /// Its program, its operands of one shape; `None` where it has none for `scalars`.
    fn of_one_shape(self, scalars: [f32; 2], scope: Scope) -> Option<Code> {
        use Format::{Fp32, Int32};
        use LReg as R;
        use SfpuOp as Op;
        let s = scalars[0];
        Some(match self {
            Op::Chain(id) => id.chain().code(scope)?,
            Op::Approx(op) => approx::code(op, scope),
            Op::Binary(op) => binary::code(op, scalars, scope)?,
            Op::Exact(op) => exact::code(op, scalars, scope)?,
            Op::AddRow => binary::code_with_row(BinaryOp::Add, scalars, scope)?,

            Op::MaskWhere | Op::IntMaskWhere | Op::BoolMaskWhere => exact::mask_where(scope),
            Op::BoolNot => exact::bool_not(scope),
            Op::Fill => exact::fill(s, scope),
            Op::IntNot => integer::not(scope),
            Op::IntScalar(op) => integer::code_with_scalar(op, s.to_bits(), scope),
            Op::Rem => rem::code(Variant::Exact, Divisor::Tile, scope),
            Op::RemScalar => rem::code(Variant::Exact, Divisor::Scalar(s), scope),

            Op::Round(op) => cast::round(op, scope),
            Op::HardwareRound(precision, rounding) => {
                cast::hardware_round(precision, rounding, scope)
            }
            Op::Pow2Floor => cast::pow2_floor(scope),
            Op::Pow2FloorInv => cast::pow2_floor_inv(scope),
            Op::F32ToI32 => cast::f32_to_i32(scope),
            Op::IndexToI32 => cast::index_to_i32(scope),
            Op::I32ToF32 | Op::BoolToF32 => cast::i32_to_f32(scope),
            Op::BoolToI32 => cast::bool_to_i32(scope),

            Op::MulScalar => arith::with_scalar(s, scope, |p| p.mul(R::L0, R::L3, R::L2)),
            Op::AddScalar => arith::with_scalar(s, scope, |p| p.add(R::L0, R::L3, R::L2)),
            Op::DivScalar => arith::div_scalar(s, scope),
            Op::MulAdd => arith::then_add_to_c(scope, |p| p.mul(R::L0, R::L1, R::L2)),
            Op::AddAdd => arith::then_add_to_c(scope, |p| p.add(R::L0, R::L1, R::L2)),
            Op::Recip => arith::recip(scope),
            Op::Relu => arith::relu(None, scope),
            Op::ReluBackward => arith::relu(Some(B_ROW), scope),
            Op::Silu => arith::silu(None, scope),
            Op::SiluMul => arith::silu(Some(B_ROW), scope),
            Op::SigmoidBackward => arith::sigmoid_backward(scope),
            Op::LogSigmoidBackward => arith::log_sigmoid_backward(scope),

            Op::Sqrt => lanewise(scope, Fp32, |p, _| {
                sqrt_program(p, R::L0, R::L7, Root::Square)
            }),
            Op::Rsqrt => lanewise(scope, Fp32, |p, _| {
                sqrt_program(p, R::L0, R::L7, Root::InverseSquare)
            }),
            Op::Pow => pow(PowY::Row(B_ROW), scope),
            Op::PowInt => pow(PowY::IntRow(B_ROW), scope),
            Op::PowScalar => pow(PowY::Scalar(s), scope),
            Op::Exp => lanewise(scope, Fp32, |p, _| exp_program(p, R::L0, R::L7)),
            Op::Expm1 => lanewise(scope, Fp32, |p, _| expm1_program(p, R::L0, R::L7)),
            Op::Log => lanewise(scope, Fp32, |p, _| log_program(p, R::L0, R::L7)),
            Op::Log1p => lanewise(scope, Int32, |p, o| {
                log1p_program(p, R::L0, R::L7, SPILL_ROW + o)
            }),

            Op::Sigmoid => lanewise(scope, Fp32, |p, o| sigmoid_program(p, SPILL_ROW + o)),
            Op::LogSigmoid => lanewise(scope, Int32, |p, o| log_sigmoid_program(p, SPILL_ROW + o)),
            Op::Tanh => lanewise(scope, Int32, |p, o| tanh_program(p, SPILL_ROW + o)),
            Op::Erf => lanewise(scope, Int32, |p, o| erf_program(p, SPILL_ROW + o)),
            Op::Gelu => lanewise(scope, Int32, |p, o| {
                gelu_exp_program(p, SPILL_ROW + o);
                gelu_program(p, SPILL_ROW + o, None);
            }),
            Op::GeluBackward => lanewise(scope, Int32, |p, o| {
                gelu_exp_program(p, SPILL_ROW + o);
                gelu_program(p, SPILL_ROW + o, Some(B_ROW + o));
            }),

            Op::Sinh => lanewise(scope, Int32, |p, o| {
                sinh_cosh_program(p, SPILL_ROW + o, Hyperbolic::Sinh)
            }),
            Op::Cosh => lanewise(scope, Int32, |p, o| {
                sinh_cosh_program(p, SPILL_ROW + o, Hyperbolic::Cosh)
            }),
            Op::Asinh => lanewise(scope, Int32, |p, o| {
                asinh_acosh_program(p, SPILL_ROW + o, AreaHyperbolic::Asinh)
            }),
            Op::Acosh => lanewise(scope, Int32, |p, o| {
                asinh_acosh_program(p, SPILL_ROW + o, AreaHyperbolic::Acosh)
            }),
            Op::Atanh => lanewise(scope, Int32, |p, o| atanh_program(p, SPILL_ROW + o)),
            Op::Sin => lanewise(scope, Int32, |p, o| {
                sin_cos_program(p, SPILL_ROW + o, Circular::Sin)
            }),
            Op::Cos => lanewise(scope, Int32, |p, o| {
                sin_cos_program(p, SPILL_ROW + o, Circular::Cos)
            }),
            Op::Tan => lanewise(scope, Int32, |p, o| tan_program(p, SPILL_ROW + o)),
            Op::Asin => lanewise(scope, Int32, |p, o| {
                asin_acos_program(p, SPILL_ROW + o, ArcCircular::Asin)
            }),
            Op::Acos => lanewise(scope, Int32, |p, o| {
                asin_acos_program(p, SPILL_ROW + o, ArcCircular::Acos)
            }),
            Op::Atan => lanewise(scope, Int32, |p, o| atan_program(p, SPILL_ROW + o)),
            Op::Atan2 => lanewise(scope, Int32, |p, o| {
                p.load(R::L1, Int32, B_ROW + o);
                atan2_program(p, SPILL_ROW + o);
            }),
        })
    }
}
