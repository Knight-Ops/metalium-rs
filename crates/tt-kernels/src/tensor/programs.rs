//! How many tiles one run of an SFPU op or a reduction takes, and its role programs.

use tt_isa::dm::TILE_SLOT;

use super::eltwise::Eltwise;
use super::error::{Result, TensorError};
use super::reduce::{finishing, ReduceThen};
use super::work::Step;
use crate::code::Programs;
use crate::memo::{KeptPrograms, MemoCache, Scalar, MOST};
use crate::sfpu::SfpuOp;

pub(crate) type SfpuPrograms = (crate::sfpu::kernel::Layout, Programs);

#[cfg(test)]
pub(crate) fn sfpu_group_for_tests(
    kind: SfpuOp,
    scalar: f32,
    operands: crate::sfpu::kernel::Operands,
) -> usize {
    let bcast = if kind == crate::kind::ADD_ROW {
        crate::sfpu::ops::Broadcast::Row
    } else {
        crate::sfpu::ops::Broadcast::None
    };
    let kind = if kind == crate::kind::ADD_ROW {
        crate::kind::ADD
    } else {
        kind
    };
    sfpu_group(
        Eltwise {
            scalar2: 0.0,
            kind,
            scalar,
        },
        bcast,
        operands,
        false,
        crate::sfpu::kernel::Formats::FP32,
    )
}

/// `half`: in half the arena, for a pipelined run.
pub(crate) fn sfpu_group(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    half: bool,
    formats: crate::sfpu::kernel::Formats,
) -> usize {
    // Measuring builds the op's role programs twice over: once per op kind,
    // scalar, broadcast and formats, not once per op.
    // By the arena's end too (`crate::l1::arena`): a group is sized from it.
    type Key = (
        (SfpuOp, Scalar, Scalar),
        crate::sfpu::ops::Broadcast,
        bool,
        crate::sfpu::kernel::Formats,
        u64,
    );
    static MEMO: MemoCache<Key, usize> = MemoCache::bounded("SFPU group sizes", MOST);
    let key = (op.key(), bcast, half, formats, crate::l1::arena().end);
    MEMO.get_or_build(key, || {
        measure_sfpu_group(op, bcast, operands, half, formats)
    })
}

fn measure_sfpu_group(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    half: bool,
    formats: crate::sfpu::kernel::Formats,
) -> usize {
    const GROUP: usize = 64;
    // The programs' lengths, which do not depend on where the layout sits: measured in the whole of
    // `DATA`, whatever the arena, and not noted as the op's.
    let lens = |n: usize| -> [usize; 3] {
        let layout = crate::l1::unnoted(|| {
            crate::sfpu::kernel::plan_layout_in(n, operands, tt_isa::l1::DATA)
        })
        .expect("two tiles always fit DATA");
        let (_, math) = crate::sfpu::ops::code_for_rows_as(
            op.kind,
            [op.scalar, op.scalar2],
            bcast,
            32,
            formats.out.quantized(),
        )
        .expect("checked by the caller");
        crate::sfpu::kernel::roles_code_as(&layout, operands, &math, formats)
            .0
            .map(|p| p.len())
    };
    // Two tiles and three: a run of two or more repeats one tile's block
    // (`sfpu::kernel::roles_looped`), so nothing grows a tile, and the bound is
    // only the arena's; a role that did grow is bounded by its slot.
    let (two, three) = (lens(2), lens(3));
    let max = tt_isa::mailbox::PROGRAM_MAX as usize;
    let by_program = (0..3)
        .map(|r| {
            let per = three[r].saturating_sub(two[r]);
            let fixed = two[r].saturating_sub(2 * per);
            assert!(fixed < max, "a run's fixed program exceeds its slot");
            (max - fixed).checked_div(per).unwrap_or(usize::MAX)
        })
        .min()
        .unwrap();
    let arena = if half {
        crate::matmul::half()
    } else {
        crate::l1::arena().len()
    };
    GROUP
        .min(crate::sfpu::kernel::max_tiles_in(operands, arena))
        .min(by_program)
        .max(1)
}

/// One run's layout and role programs over the L1 it was given (`l1`, `tile_op::allocate`),
/// memoised by op, scalar, length and `half` (the half of the arena a pipelined run is staged in;
/// `None` for the whole arena), which with the arena's end fix where it was placed; `b_once`: a
/// column's one tile of `B` held for the whole run ([`row_runs`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sfpu_programs(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    len: usize,
    half: Option<u8>,
    rows: u32,
    b_once: bool,
    formats: crate::sfpu::kernel::Formats,
    l1: &crate::l1::Placed,
) -> Result<SfpuPrograms> {
    #[derive(PartialEq, Eq, Hash)]
    struct Key {
        /// The op and the numbers its caller gives it.
        op: (SfpuOp, Scalar, Scalar),
        bcast: crate::sfpu::ops::Broadcast,
        operands: crate::sfpu::kernel::Operands,
        len: usize,
        /// With the arena's end, where the run was placed.
        half: Option<u8>,
        rows: u32,
        b_once: bool,
        formats: crate::sfpu::kernel::Formats,
    }
    static KEPT: KeptPrograms<Key, SfpuPrograms> = KeptPrograms::new("SFPU programs");
    let key = Key {
        op: op.key(),
        bcast,
        operands,
        len,
        half,
        rows,
        b_once,
        formats,
    };
    let kept = KEPT.get_or_build(key, l1, |keep, k, l1| {
        // `B` held once uses the first of its slots.
        let layout = crate::sfpu::kernel::Layout {
            b_once: k.b_once,
            b_per: None,
            ..crate::sfpu::kernel::Layout::placed(k.len, k.operands, l1)
        };
        let (kind, scalar, scalar2) = k.op;
        let (_, math) = crate::sfpu::ops::code_for_rows_as(
            kind,
            [scalar.get(), scalar2.get()],
            k.bcast,
            k.rows,
            k.formats.out.quantized(),
        )
        .expect("checked by the caller");
        let roles = crate::sfpu::kernel::roles_code_as(&layout, k.operands, &math, k.formats);
        (layout, keep.programs(roles))
    });
    Ok(kept)
}

pub(crate) type ReducePrograms = (crate::sfpu::reduce::Layout, Programs);

pub(crate) fn reduce_group(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    per: usize,
    valid: u32,
    half: bool,
    then: ReduceThen,
) -> Option<usize> {
    use crate::sfpu::reduce::{Axis, ReduceOp};
    // By the arena's end too (`crate::l1::arena`): a group is sized from it.
    type Key = (ReduceOp, Axis, usize, u32, bool, ReduceThen, u64);
    static MEMO: MemoCache<Key, Option<usize>> = MemoCache::bounded("reduction group sizes", MOST);
    let key = (op, axis, per, valid, half, then, crate::l1::arena().end);
    MEMO.get_or_build(key, || {
        measure_reduce_group(op, axis, per, valid, half, then)
    })
}

fn measure_reduce_group(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    per: usize,
    valid: u32,
    half: bool,
    then: ReduceThen,
) -> Option<usize> {
    use crate::sfpu::reduce::{math_programs, plan_layout, roles_code};
    const GROUP: usize = 64;
    let arena = if half {
        crate::matmul::half()
    } else {
        crate::l1::arena().len()
    };
    let slots = (arena / TILE_SLOT) as usize;
    let by_slots = slots / (per + 1);
    if by_slots == 0 {
        return None;
    }
    let (inputs, _) = math_programs(op, axis, per, valid);
    let fin = finishing(op, axis, then)?;
    // Measured, not the op's: not noted (`crate::l1::unnoted`), as an SFPU group's are.
    let lens = |n: usize| -> Option<[usize; 3]> {
        let layout = crate::l1::unnoted(|| plan_layout(n, per)).ok()?;
        // As stored: a repeated block once, with its loop table
        // (`sfpu::reduce::roles_code`).
        let (code, loops) = roles_code(&layout, &inputs, &fin);
        Some(std::array::from_fn(|t| code[t].len() + loops[t].len() + 1))
    };
    let max = tt_isa::mailbox::PROGRAM_MAX as usize;
    let one = lens(1)?;
    if one.iter().any(|&l| l > max) {
        return None;
    }
    if by_slots == 1 {
        return Some(1);
    }
    // Two outputs and three: looped, a further output costs nothing.
    let two = lens(2)?;
    if two.iter().any(|&l| l > max) {
        return Some(1);
    }
    if by_slots == 2 {
        return Some(2);
    }
    let three = lens(3)?;
    let by_program = (0..3)
        .map(|r| {
            let per_out = three[r].saturating_sub(two[r]);
            let fixed = two[r].saturating_sub(2 * per_out);
            (max - fixed).checked_div(per_out).unwrap_or(usize::MAX)
        })
        .min()
        .unwrap();
    Some(GROUP.min(by_slots).min(by_program).max(1))
}

/// One run's layout and role programs over the L1 it was given; `half` and `l1` as for
/// [`sfpu_programs`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_programs(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    len: usize,
    per: usize,
    valid: u32,
    half: Option<u8>,
    then: ReduceThen,
    l1: &crate::l1::Placed,
) -> Result<ReducePrograms> {
    use crate::sfpu::reduce::{math_programs, roles_code, Axis, Layout, ReduceOp};
    #[derive(PartialEq, Eq, Hash)]
    struct Key {
        op: ReduceOp,
        axis: Axis,
        len: usize,
        per: usize,
        valid: u32,
        /// With the arena's end, where the run was placed.
        half: Option<u8>,
        /// The kind applied to the result, and its number.
        then: Option<(SfpuOp, Scalar)>,
    }
    static KEPT: KeptPrograms<Key, ReducePrograms> = KeptPrograms::new("reduction programs");
    let key = Key {
        op,
        axis,
        len,
        per,
        valid,
        half,
        then: then.map(|(kind, by)| (kind, f32::from_bits(by).into())),
    };
    KEPT.get_or_try_build(key, l1, |keep, k, l1| {
        let layout = Layout::placed(k.len, k.per, l1);
        let (inputs, _) = math_programs(k.op, k.axis, k.per, k.valid);
        let then = k.then.map(|(kind, by)| (kind, by.get().to_bits()));
        let fin = finishing(k.op, k.axis, then).ok_or_else(|| {
            TensorError::Shape("a reduction's finishing kind is no exact one".into())
        })?;
        let roles = roles_code(&layout, &inputs, &fin);
        Ok((layout, keep.programs(roles)))
    })
}

/// An element-wise program as [`code_for_rows_as`](crate::sfpu::ops::code_for_rows_as) names it.
#[derive(Copy, Clone, Debug)]
pub(crate) struct RowsOp {
    pub kind: SfpuOp,
    pub scalar: f32,
    pub bcast: crate::sfpu::ops::Broadcast,
    /// The tensor rows of each tile that are computed.
    pub rows: u32,
}

impl RowsOp {
    /// `kind` over whole tiles, each with its own of the other operands'.
    pub(crate) fn whole(kind: SfpuOp) -> Self {
        RowsOp {
            kind,
            scalar: 0.0,
            bcast: crate::sfpu::ops::Broadcast::None,
            rows: 32,
        }
    }

    /// Most tiles a run of it takes ([`sfpu_group`]), whatever its rows.
    pub(crate) fn most_tiles(
        self,
        operands: crate::sfpu::kernel::Operands,
        formats: crate::sfpu::kernel::Formats,
    ) -> usize {
        let op = Eltwise {
            kind: self.kind,
            scalar: self.scalar,
            scalar2: 0.0,
        };
        sfpu_group(op, self.bcast, operands, false, formats)
    }
}

/// Where the caller placed a run's operands and result.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RunSlots {
    pub tiles: usize,
    pub a_at: u64,
    pub b_at: Option<u64>,
    /// `B` is one slot for the whole run ([`Layout::b_once`](crate::sfpu::kernel::Layout::b_once)).
    pub b_once: bool,
    pub c_at: Option<u64>,
    pub out_at: u64,
}

impl RunSlots {
    /// `tiles` tiles from `a_at`, their results from `out_at`.
    pub(crate) fn unary(tiles: usize, a_at: u64, out_at: u64) -> Self {
        RunSlots {
            tiles,
            a_at,
            b_at: None,
            b_once: false,
            c_at: None,
            out_at,
        }
    }

    /// Each tile with its own of `B`'s, from `b_at`.
    pub(crate) fn by(self, b_at: u64) -> Self {
        RunSlots {
            b_at: Some(b_at),
            b_once: false,
            ..self
        }
    }

    /// Every tile with the one of `B` at `b_at`: a column.
    pub(crate) fn by_column(self, b_at: u64) -> Self {
        RunSlots {
            b_at: Some(b_at),
            b_once: true,
            ..self
        }
    }

    /// And each tile with its own of `C`'s, from `c_at`.
    pub(crate) fn and(self, c_at: u64) -> Self {
        RunSlots {
            c_at: Some(c_at),
            ..self
        }
    }
}

/// `op` over a run placed by hand: one kernel of a job that has several.
pub(crate) fn placed_run(
    op: RowsOp,
    slots: RunSlots,
    formats: crate::sfpu::kernel::Formats,
) -> Result<Step> {
    use crate::sfpu::kernel::{plan_layout, roles_code_as, Formats, Layout};
    use crate::sfpu::ops::{code_for_rows_as, Broadcast};
    #[derive(PartialEq, Eq, Hash)]
    struct Key {
        kind: SfpuOp,
        scalar: Scalar,
        bcast: Broadcast,
        rows: u32,
        slots: RunSlots,
        formats: Formats,
    }
    static KEPT: KeptPrograms<Key, SfpuPrograms> = KeptPrograms::new("placed SFPU runs");
    let key = Key {
        kind: op.kind,
        scalar: op.scalar.into(),
        bcast: op.bcast,
        rows: op.rows,
        slots,
        formats,
    };
    let (layout, programs) = KEPT.get_or_try_build(key, (), |keep, k, ()| {
        let (quantized, slots) = (k.formats.out.quantized(), k.slots);
        let (operands, math) =
            code_for_rows_as(k.kind, [k.scalar.get(), 0.0], k.bcast, k.rows, quantized)
                .ok_or_else(|| {
                    TensorError::Shape(format!(
                        "no program for kind {:#x} over {:?}",
                        k.kind, k.bcast
                    ))
                })?;
        let planned =
            plan_layout(slots.tiles, operands).map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = Layout {
            tiles: slots.tiles,
            a_at: slots.a_at,
            b_at: slots.b_at,
            b_once: slots.b_once,
            b_per: None,
            c_at: slots.c_at,
            out_at: slots.out_at,
            sems: planned.sems,
            init: planned.init,
        };
        let roles = roles_code_as(&layout, operands, &math, k.formats);
        Ok::<_, TensorError>((layout, keep.programs(roles)))
    })?;
    Ok(Step::kernel(programs, layout.init, None))
}

/// One output of `op` over the columns of `per` tiles at `in_at`, the last one's first `valid`
/// columns, packed at `out_at`: [`placed_run`]'s twin for a reduction.
pub(crate) fn placed_reduction(
    op: crate::sfpu::reduce::ReduceOp,
    per: usize,
    valid: u32,
    [in_at, out_at]: [u64; 2],
) -> Result<Step> {
    use crate::sfpu::reduce::{math_programs, plan_layout, roles_code, Axis, Layout, ReduceOp};
    #[derive(PartialEq, Eq, Hash)]
    struct Key {
        op: ReduceOp,
        per: usize,
        valid: u32,
        at: [u64; 2],
    }
    static KEPT: KeptPrograms<Key, ReducePrograms> = KeptPrograms::new("placed reductions");
    let key = Key {
        op,
        per,
        valid,
        at: [in_at, out_at],
    };
    let (layout, programs) = KEPT.get_or_try_build(key, (), |keep, k, ()| {
        let (inputs, _) = math_programs(k.op, Axis::Cols, k.per, k.valid);
        let fin = finishing(k.op, Axis::Cols, None)
            .ok_or_else(|| TensorError::Shape(format!("{:?} has no plain fold", k.op)))?;
        let planned = plan_layout(1, k.per).map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = Layout {
            in_at: k.at[0],
            out_at: k.at[1],
            ..planned
        };
        let roles = roles_code(&layout, &inputs, &fin);
        Ok::<_, TensorError>((layout, keep.programs(roles)))
    })?;
    Ok(Step::kernel(programs, layout.init, None))
}
