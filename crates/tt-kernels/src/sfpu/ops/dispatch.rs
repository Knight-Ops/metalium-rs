//! From an operation to its whole-tile program: what the kernels, the sessions and the fusers ask for.

use tt_isa::isa::Instruction;

use crate::code::Code;

use super::super::kernel::{Operands, A_ROW, B_ROW, OUT_ROW, SPILL_ROW};
use super::super::op_kind::{BinaryOp, SfpuOp};
use super::super::{approx, integer, Format, LReg, LoopPolicy, Program};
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

/// [`code_for`] for tiles of which only the first `rows` tensor rows are computed
/// (`super::with_rows`): the other rows of the output tile are left as `Dst` held them. Where
/// not [`row_limited_at`] (32 rows, other kinds), [`code_for`].
pub fn code_for_rows(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    rows: u32,
) -> Option<(Operands, Code)> {
    if !row_limited_at(kind, rows) {
        return code_for(kind, scalars, bcast);
    }
    super::with_rows(rows, || code_for(kind, scalars, bcast))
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
    let build = || {
        code_for(kind, scalars, bcast).map(|(o, c)| {
            if quantized {
                (o, c.then(crate::bf16::quantize_code(OUT_ROW)))
            } else {
                (o, c)
            }
        })
    };
    if !row_limited_at(kind, rows) {
        build()
    } else {
        super::with_rows(rows, build)
    }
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
    let op = SfpuOp::try_from(kind).ok()?;
    if bcast != Broadcast::None && !op.facts().broadcasts {
        return None;
    }
    match (bcast, op) {
        (Broadcast::None | Broadcast::Block, _) => Some((op.operands(), op.code(scalars)?)),
        (Broadcast::Col, _) => {
            let mut p = Program::with_policy(LoopPolicy::Unrolled);
            p.broadcast_col0(B_ROW);
            let code = p.finish_code().then(op.code(scalars)?);
            Some((Operands::ColBroadcast, code))
        }
        (Broadcast::Row, SfpuOp::Binary(op)) => {
            Some((Operands::RowBroadcast, binary::code_with_row(op, scalars)?))
        }
        // A chain's links are same-shape programs: a column is copied out first, a row is not.
        (Broadcast::Row, _) => None,
    }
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
fn lanewise(fmt: Format, lanes: impl Fn(&mut Program, u32)) -> Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, fmt, A_ROW + o);
        lanes(p, o);
        p.store(LReg::L7, fmt, OUT_ROW + o);
    });
    p.finish_code()
}

/// `powf(x, y)`, `y` from where it says.
fn pow(y: PowY) -> Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        pow_program(p, A_ROW + o, y.at(o));
        p.store(LReg::L7, Format::Int32, OUT_ROW + o);
    });
    p.finish_code()
}

impl SfpuOp {
    /// Its whole-tile program, its operands of one shape; `None` where it has none for `scalars`.
    fn code(self, scalars: [f32; 2]) -> Option<Code> {
        use Format::{Fp32, Int32};
        use LReg as R;
        use SfpuOp as Op;
        let s = scalars[0];
        Some(match self {
            Op::Chain(id) => id.chain().code()?,
            Op::Approx(op) => approx::code(op),
            Op::Binary(op) => binary::code(op, scalars)?,
            Op::Exact(op) => exact::code(op, scalars)?,
            Op::AddRow => binary::code_with_row(BinaryOp::Add, scalars)?,

            Op::MaskWhere | Op::IntMaskWhere | Op::BoolMaskWhere => exact::mask_where(),
            Op::BoolNot => exact::bool_not(),
            Op::Fill => exact::fill(s),
            Op::IntNot => integer::not(),
            Op::IntScalar(op) => integer::code_with_scalar(op, s.to_bits()),
            Op::Rem => rem::code(Variant::Exact, Divisor::Tile),
            Op::RemScalar => rem::code(Variant::Exact, Divisor::Scalar(s)),

            Op::Round(op) => cast::round(op),
            Op::HardwareRound(precision, rounding) => cast::hardware_round(precision, rounding),
            Op::Pow2Floor => cast::pow2_floor(),
            Op::Pow2FloorInv => cast::pow2_floor_inv(),
            Op::F32ToI32 => cast::f32_to_i32(),
            Op::IndexToI32 => cast::index_to_i32(),
            Op::I32ToF32 | Op::BoolToF32 => cast::i32_to_f32(),
            Op::BoolToI32 => cast::bool_to_i32(),

            Op::MulScalar => arith::with_scalar(s, |p| p.mul(R::L0, R::L3, R::L2)),
            Op::AddScalar => arith::with_scalar(s, |p| p.add(R::L0, R::L3, R::L2)),
            Op::DivScalar => arith::div_scalar(s),
            Op::MulAdd => arith::then_add_to_c(|p| p.mul(R::L0, R::L1, R::L2)),
            Op::AddAdd => arith::then_add_to_c(|p| p.add(R::L0, R::L1, R::L2)),
            Op::Recip => arith::recip(),
            Op::Relu => arith::relu(None),
            Op::ReluBackward => arith::relu(Some(B_ROW)),
            Op::Silu => arith::silu(None),
            Op::SiluMul => arith::silu(Some(B_ROW)),
            Op::SigmoidBackward => arith::sigmoid_backward(),
            Op::LogSigmoidBackward => arith::log_sigmoid_backward(),

            Op::Sqrt => lanewise(Fp32, |p, _| sqrt_program(p, R::L0, R::L7, Root::Square)),
            Op::Rsqrt => lanewise(Fp32, |p, _| {
                sqrt_program(p, R::L0, R::L7, Root::InverseSquare)
            }),
            Op::Pow => pow(PowY::Row(B_ROW)),
            Op::PowInt => pow(PowY::IntRow(B_ROW)),
            Op::PowScalar => pow(PowY::Scalar(s)),
            Op::Exp => lanewise(Fp32, |p, _| exp_program(p, R::L0, R::L7)),
            Op::Expm1 => lanewise(Fp32, |p, _| expm1_program(p, R::L0, R::L7)),
            Op::Log => lanewise(Fp32, |p, _| log_program(p, R::L0, R::L7)),
            Op::Log1p => lanewise(Int32, |p, o| log1p_program(p, R::L0, R::L7, SPILL_ROW + o)),

            Op::Sigmoid => lanewise(Fp32, |p, o| sigmoid_program(p, SPILL_ROW + o)),
            Op::LogSigmoid => lanewise(Int32, |p, o| log_sigmoid_program(p, SPILL_ROW + o)),
            Op::Tanh => lanewise(Int32, |p, o| tanh_program(p, SPILL_ROW + o)),
            Op::Erf => lanewise(Int32, |p, o| erf_program(p, SPILL_ROW + o)),
            Op::Gelu => lanewise(Int32, |p, o| {
                gelu_exp_program(p, SPILL_ROW + o);
                gelu_program(p, SPILL_ROW + o, None);
            }),
            Op::GeluBackward => lanewise(Int32, |p, o| {
                gelu_exp_program(p, SPILL_ROW + o);
                gelu_program(p, SPILL_ROW + o, Some(B_ROW + o));
            }),

            Op::Sinh => lanewise(Int32, |p, o| {
                sinh_cosh_program(p, SPILL_ROW + o, Hyperbolic::Sinh)
            }),
            Op::Cosh => lanewise(Int32, |p, o| {
                sinh_cosh_program(p, SPILL_ROW + o, Hyperbolic::Cosh)
            }),
            Op::Asinh => lanewise(Int32, |p, o| {
                asinh_acosh_program(p, SPILL_ROW + o, AreaHyperbolic::Asinh)
            }),
            Op::Acosh => lanewise(Int32, |p, o| {
                asinh_acosh_program(p, SPILL_ROW + o, AreaHyperbolic::Acosh)
            }),
            Op::Atanh => lanewise(Int32, |p, o| atanh_program(p, SPILL_ROW + o)),
            Op::Sin => lanewise(Int32, |p, o| {
                sin_cos_program(p, SPILL_ROW + o, Circular::Sin)
            }),
            Op::Cos => lanewise(Int32, |p, o| {
                sin_cos_program(p, SPILL_ROW + o, Circular::Cos)
            }),
            Op::Tan => lanewise(Int32, |p, o| tan_program(p, SPILL_ROW + o)),
            Op::Asin => lanewise(Int32, |p, o| {
                asin_acos_program(p, SPILL_ROW + o, ArcCircular::Asin)
            }),
            Op::Acos => lanewise(Int32, |p, o| {
                asin_acos_program(p, SPILL_ROW + o, ArcCircular::Acos)
            }),
            Op::Atan => lanewise(Int32, |p, o| atan_program(p, SPILL_ROW + o)),
            Op::Atan2 => lanewise(Int32, |p, o| {
                p.load(R::L1, Int32, B_ROW + o);
                atan2_program(p, SPILL_ROW + o);
            }),
        })
    }
}
