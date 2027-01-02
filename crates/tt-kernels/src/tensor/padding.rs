//! What a tensor's padding holds, what each op needs of it and leaves in it, and the fill that
//! repairs it.

use std::ops::Range;

use tt_isa::dm::{record, words};
use tt_isa::l1::SLOT_DATA;

use super::eltwise::Eltwise;
use super::error::Result;
use super::product::Operand;
use super::work::{
    arena_group, runs, scratch, staging, Job, Step, TransferBatch, TRANSFER_SIDE_MAX,
};
use super::{DramTensor, Elem};
use crate::matmul::FACE_DATUMS;
use crate::sfpu::op_kind::{ApproxOp, BinaryOp, ExactOp, SfpuOp};

#[cfg(test)]
mod tests;

/// What a tensor's padding holds: the datums of its edge tiles past its last
/// row or column. A tensor with no ragged edge has none, and is always
/// [`Pad::Zero`] (`DramTensor::set_pad`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pad {
    /// Zeros, of either sign: the identity of a sum, so a matmul's `K` and a
    /// column sum may run over it.
    Zero,
    /// Whatever an op left there.
    Undefined,
}

/// What an op needs of an input's padding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PadNeed {
    /// Nothing: the op never lets padding reach a real datum.
    Any,
    /// [`Pad::Zero`].
    Zero,
}

/// An op's padding rules, as data: what it needs of each input's padding and
/// what it leaves in its output's, from the op's algebra (`f(0) == 0` is a
/// fact about `f`). Part of every device op's definition
/// (`docs/guide/adding-an-op.md`, "Padding declared").
pub trait OpPadding {
    fn requires(&self, input: usize) -> PadNeed;
    /// The output's padding, given the inputs' tensors (their pads and shapes).
    fn produces(&self, inputs: &[&DramTensor]) -> Pad;
}

/// [`sum_rows`](super::sum_rows)'s padding rules. It reads only a ragged tensor's valid rows
/// (`record::SUM`), so it needs nothing of the input's padding; its output's
/// padding rows are zeroed, and its padding columns are sums of the input's.
pub struct SumRows;

impl OpPadding for SumRows {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        let a = inputs[0];
        if a.cols % 32 == 0 || a.pad() == Pad::Zero {
            Pad::Zero
        } else {
            Pad::Undefined
        }
    }
}

/// [`matmul_dram`](fn@super::matmul_dram)'s padding rules. The Matrix Unit runs over whole tiles, so
/// both operands' padding along `K` enters every product; zero there, and
/// along `M` and `N`, gives zero in the output's padding too.
pub struct MatmulPadding;

impl OpPadding for MatmulPadding {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Zero
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Zero
    }
}

/// For `op(A) @ op(B)`, per operand: is its `K` whole tiles while it has padding
/// elsewhere? Then its padding is all off `K` -- `op(A)`'s past `M`, `op(B)`'s past
/// `N` -- where it reaches only the output's padding rows (columns), never a real
/// datum, so the operand needs no refill whatever it holds there; the output's
/// padding is then undefined unless the operand's was zero. `false` for an
/// operand with no padding at all, or with padding along `K`, which the matmul
/// needs zero ([`MatmulPadding`]).
pub fn matmul_padding_off_k(a: Operand<'_>, b: Operand<'_>) -> [bool; 2] {
    let ([am, ak], [bk, bn]) = (a.dims(), b.dims());
    [ak % 32 == 0 && am % 32 != 0, bk % 32 == 0 && bn % 32 != 0]
}

impl OpPadding for Eltwise {
    /// The data mover computes a tile's datums independently, so padding
    /// never reaches a real datum.
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        if !self.zero_from(inputs) {
            return Pad::Undefined;
        }
        // Zero because theirs is: only now is it asked for (`DramTensor::pad`).
        for t in inputs {
            t.pad();
        }
        Pad::Zero
    }
}

/// Whether `x` is a zero of either sign.
fn is_zero(x: f32) -> bool {
    x.to_bits() & 0x7fff_ffff == 0
}

impl Eltwise {
    /// Is the output's padding zero, by the inputs' claims and shapes?
    fn zero_from(&self, inputs: &[&DramTensor]) -> bool {
        let zero = |i: usize| (inputs.get(i)).is_some_and(|t| t.claimed_pad() == Pad::Zero);
        if let (Some(a), Some(b)) = (inputs.first(), inputs.get(1)) {
            if (b.rows, b.cols) != (a.rows, a.cols) || self.kind == SfpuOp::AddRow {
                let along_clear = if b.rows == 1 {
                    a.rows % 32 == 0
                } else {
                    a.cols % 32 == 0
                };
                return zero(0) && self.zero_beside_broadcast(zero(1) && along_clear);
            }
        }
        self.zero_of([zero(0), zero(1), zero(2)])
    }

    /// Where `a`'s padding is zero and `b` is broadcast: is the output's zero? A broadcast operand goes into the
    /// padding of the dimension it is broadcast along: `0 + b` there is `b`. `clear` says there is no padding along
    /// it and `b`'s other padding is zero: the output's is then `0 (op) 0`.
    fn zero_beside_broadcast(&self, clear: bool) -> bool {
        match self.kind {
            SfpuOp::AddRow => clear,
            SfpuOp::Binary(op) => match op {
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::BoolOr | BinaryOp::BoolXor => clear,
                // `0 && b` is false whatever `b` is, and `mask ? 0 : 0` zero.
                BinaryOp::BoolAnd => true,
                BinaryOp::MaskFill => is_zero(self.scalar),
                BinaryOp::IntMaskFill | BinaryOp::BoolMaskFill => self.scalar.to_bits() == 0,
                // Claimed of none.
                BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::AddRelu
                | BinaryOp::SubExp
                | BinaryOp::Compare(_)
                | BinaryOp::ScaleMaskFill
                | BinaryOp::Prelu
                | BinaryOp::Int(_) => false,
            },
            // A chain's column; no other operation takes a broadcast.
            _ => false,
        }
    }

    /// Does it give a zero (of either sign) of operands that are zero where `a`, `b` and `c` say, whatever the
    /// others are? From the operation's algebra, its scalars known (`f(0) == 0`); `false` also where nothing is
    /// claimed, which costs a fill and no result.
    fn zero_of(&self, [a, b, c]: [bool; 3]) -> bool {
        let (s, s2) = (self.scalar, self.scalar2);
        match self.kind {
            SfpuOp::Binary(op) => match op {
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => a && b,
                // `false && b`, `false || false`, `false != false`.
                BinaryOp::BoolAnd => a || b,
                BinaryOp::BoolOr | BinaryOp::BoolXor => a && b,
                BinaryOp::Compare(cmp) => a && b && !cmp.holds(0.0, 0.0),
                BinaryOp::MaskFill => a && (b || is_zero(s)),
                // Raw words, so zero is the all-zero word alone (the
                // float kinds' `-0.0` is `i32::MIN` here).
                BinaryOp::IntMaskFill | BinaryOp::BoolMaskFill => a && (b || s.to_bits() == 0),
                BinaryOp::Prelu => a,
                // `0 / 0` is a NaN and `e^(0 - 0)` one.
                BinaryOp::Div | BinaryOp::SubExp => false,
                BinaryOp::AddRelu | BinaryOp::ScaleMaskFill | BinaryOp::Int(_) => false,
            },
            SfpuOp::Exact(op) => {
                a && match op {
                    ExactOp::Neg | ExactOp::Abs | ExactOp::Sign | ExactOp::IntAbs => true,
                    ExactOp::LeakyRelu | ExactOp::IsNan | ExactOp::IsInf => true,
                    // `f32::clamp`: `0` stays where `min <= 0 <= max`.
                    ExactOp::Clamp => s <= 0.0 && 0.0 <= s2,
                    // The scalar where it is not below (above) zero, `x` for a NaN one.
                    ExactOp::ClampMin => s.is_nan() || s <= 0.0,
                    ExactOp::ClampMax => s.is_nan() || s >= 0.0,
                    // `alpha * 0 + beta`, clamped: `beta` (or zero) where `beta <= 0`.
                    ExactOp::HardSigmoid => s.is_finite() && s2 <= 0.0,
                    ExactOp::Compare(cmp) => !cmp.holds(0.0, s),
                }
            }
            // `0 * s` is a zero unless `s` is infinite or NaN, `0 + s` only if `s` is.
            SfpuOp::MulScalar => a && s.is_finite(),
            SfpuOp::AddScalar => a && s == 0.0,
            SfpuOp::Relu => a,
            // `a > 0 ? g : 0`: zero where either is.
            SfpuOp::ReluBackward => a || b,
            SfpuOp::MaskWhere | SfpuOp::IntMaskWhere | SfpuOp::BoolMaskWhere => a && (b || c),
            // `f(±0) = ±0`.
            SfpuOp::Sqrt
            | SfpuOp::Expm1
            | SfpuOp::Tanh
            | SfpuOp::Erf
            | SfpuOp::Gelu
            | SfpuOp::Sinh
            | SfpuOp::Asinh
            | SfpuOp::Atanh
            | SfpuOp::Sin
            | SfpuOp::Tan
            | SfpuOp::Atan
            | SfpuOp::Asin => a,
            // `0^s = 0` for `s > 0`.
            SfpuOp::PowScalar => a && s > 0.0,
            // `g (1/2)` and `g 0 1`: zero with the gradient's padding.
            SfpuOp::GeluBackward | SfpuOp::SigmoidBackward | SfpuOp::LogSigmoidBackward => a && b,
            // `0 * 0.5`, then times `y`.
            SfpuOp::Silu => a,
            SfpuOp::SiluMul => a && b,
            // `atan2(+0, +0) = +0`.
            SfpuOp::Atan2 => a && b,
            // `((0 % s) + s) % s` is a zero (the sign of `s`) for a
            // finite nonzero `s`; a zero, infinite or NaN `s` gives NaN.
            SfpuOp::RemScalar => a && s.is_finite() && !is_zero(s),
            SfpuOp::Approx(op) => match op {
                ApproxOp::Tanh | ApproxOp::Gelu => a,
                ApproxOp::SiluMul => a && b,
                ApproxOp::Exp | ApproxOp::Log | ApproxOp::Recip | ApproxOp::Sigmoid => false,
            },
            // Not a zero of zeros.
            SfpuOp::BoolNot
            | SfpuOp::IntNot
            | SfpuOp::Fill
            | SfpuOp::Rem
            | SfpuOp::Pow2FloorInv
            | SfpuOp::Recip
            | SfpuOp::Rsqrt
            | SfpuOp::Exp
            | SfpuOp::Log
            | SfpuOp::Pow
            | SfpuOp::PowInt
            | SfpuOp::Sigmoid
            | SfpuOp::LogSigmoid
            | SfpuOp::Cosh
            | SfpuOp::Acosh
            | SfpuOp::Cos
            | SfpuOp::Acos => false,
            // Claimed of none: `AddRow` always has its row, broadcast.
            SfpuOp::AddRow
            | SfpuOp::DivScalar
            | SfpuOp::MulAdd
            | SfpuOp::AddAdd
            | SfpuOp::IntScalar(_)
            | SfpuOp::Round(_)
            | SfpuOp::HardwareRound(..)
            | SfpuOp::Pow2Floor
            | SfpuOp::F32ToI32
            | SfpuOp::IndexToI32
            | SfpuOp::I32ToF32
            | SfpuOp::BoolToF32
            | SfpuOp::BoolToI32
            | SfpuOp::Log1p
            | SfpuOp::Chain(_) => false,
        }
    }
}

/// The head of a [`record::FILL_PAD`] or [`record::PAD_WRITE`], as `op` says, over `count` edge tiles of `t`
/// from tile `first`, as those records number them, staged from `stage` on.
pub(super) fn edge_tiles(
    op: record::PadOp,
    t: &DramTensor,
    value: f32,
    first: u32,
    count: u32,
    stage: u32,
) -> [u32; 8] {
    let (rows, cols) = (t.rows as u32 % 32, t.cols as u32 % 32);
    record::Pad {
        op,
        value: value.to_bits(),
        first,
        count,
        rows,
        cols,
        stage,
        rt: t.grid()[0] as u32,
    }
    .encode()
}

/// The bytes of a tile's 32-bit datums that its rows from `live` on take, in two runs (rows are
/// cut in two by the faces, left and right).
fn rows_past(live: u32) -> [Range<u32>; 2] {
    let (face, row) = (4 * FACE_DATUMS, 64);
    match live {
        // The left face's rows; the right face's, and both faces below.
        0..16 => [row * live..face, face + row * live..4 * face],
        _ => [2, 3].map(|f| f * face + row * (live - 16)..(f + 1) * face),
    }
}

/// [`fill_pad`] with zeros of a tensor ragged in its rows alone, or `None` for any other: each job
/// reads one tile of `zero` (tiles of zeros, a row of them as wide as `t`, so the jobs' reads are
/// spread over the channels) and writes it over the padding rows of its edge tiles. No tile of `t`
/// is read: the mover of a [`record::FILL_PAD`] stores each datum itself, several us a tile.
pub fn fill_pad_rows(t: &DramTensor, zero: &DramTensor, units: usize) -> Result<Option<Vec<Job>>> {
    let (live, ct) = ((t.rows % 32) as u32, t.grid()[1]);
    let wide = !matches!(t.elem, Elem::Packed(_));
    if live == 0 || t.cols % 32 != 0 || !wide || zero.cols != t.cols {
        return Ok(None);
    }
    let [stage] = scratch(crate::l1::arena(), [("fill-pad zeros", 1)])?;
    let last = t.grid()[0] - 1;
    let job = |run: Range<usize>| {
        let from = zero.tile(0, run.start);
        let read = words::Move {
            op: words::MoveOp::Read,
            channel: u32::from(from.channel().index()),
            port: 0,
            offset: from.offset32(),
            l1: stage,
            len: from.len32(),
        };
        let write = run.flat_map(|j| {
            let to = t.tile(last, j);
            rows_past(live).map(|bytes| {
                words::Move {
                    op: words::MoveOp::Write,
                    channel: u32::from(to.channel().index()),
                    port: 0,
                    offset: to.offset32() + SLOT_DATA + bytes.start,
                    l1: stage + SLOT_DATA + bytes.start,
                    len: bytes.end - bytes.start,
                }
                .encode()
            })
        });
        let write: Vec<_> = write.collect();
        vec![Step::transfer("fill-pad zeros", vec![read.encode()], write)]
    };
    Ok(Some(
        runs(ct, units, TRANSFER_SIDE_MAX / 2)
            .into_iter()
            .map(job)
            .collect(),
    ))
}

/// Set `t`'s padding to `value` in place: a [`record::FILL_PAD`] over its edge
/// tiles only, dealt out in runs to `units` tiles. Nothing at all when `t`
/// has no ragged edge.
pub fn fill_pad(t: &DramTensor, value: f32, units: usize) -> Result<Vec<Job>> {
    let group = arena_group(192);
    let [rt, ct] = t.grid();
    let (rows, cols) = (t.rows % 32, t.cols % 32);
    let edges = if rows != 0 { ct } else { 0 }
        + if cols != 0 {
            rt - usize::from(rows != 0)
        } else {
            0
        };
    if edges == 0 {
        return Ok(Vec::new());
    }
    let stage = staging("fill-pad slots", group)?;
    let r = t.tensor_ref();
    // B reads each edge tile and fills its padding; NC writes it back. Batches
    // of half the staging alternate, so NC writes one while B fills the next.
    let per_batch = group / 2;
    Ok(runs(edges, units, group)
        .into_iter()
        .map(|run| {
            let batches = (run.start..run.end)
                .step_by(per_batch)
                .enumerate()
                .map(|(b, first)| {
                    let count = per_batch.min(run.end - first);
                    let at = crate::job::slot(stage, b % 2 * per_batch);
                    let side = |op| {
                        let head = edge_tiles(op, t, value, first as u32, count as u32, at);
                        vec![head, r.encode()[0], r.encode()[1]]
                    };
                    TransferBatch {
                        read: side(record::PadOp::Fill),
                        write: side(record::PadOp::Write),
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "fill-pad list",
                depth: 2,
                batches,
            }]
        })
        .collect())
}
