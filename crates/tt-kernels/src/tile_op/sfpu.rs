//! The pointwise SFPU family as a [`TileOp`]: every kind of `sfpu::ops` (`Eltwise`), unary,
//! binary with any broadcast or a number read from GDDR, and ternary, over blocks of resident tensors.

use std::sync::Arc;

use tt_isa::dm::record::TensorRef;

use super::{allocate, Access, At, Dim, Iter, Layout, Microkernel, RunCode, TileMap, TileOp};
use crate::code::Programs;
use crate::l1::{Placed, Requirements};
use crate::memo::KeptPrograms;
use crate::sfpu::kernel::Formats;
use crate::sfpu::kernel::Operands;
use crate::sfpu::ops::Broadcast;
use crate::sfpu::SfpuOp;
use crate::tensor::{
    self, Bf16Rounding, BlockOperand, DramTensor, Elem, Eltwise, Number, Result, ResultAs,
    TensorError,
};

/// `a (op) b` -- or `a (op) scalar`, or a ternary op's `c` -- over blocks of resident tensors
/// ([`BlockOperand`]: each operand's tiles read where they lie, at its parent's row stride), the
/// result a new tensor of `a`'s block's dims; with `twin`, a one-row result's data rows also
/// written packed (`tensor::packed_twin_writes`). `None` when the op has no SFPU program.
/// Integer division is refused here: it reads whole tensors (`tensor::SfpuEltwise`). `out` asks for
/// the result's element type (`tensor::eltwise_formats_as`): BF16 for an op whose result is F32 on
/// F32 operands rounds it once before its pack.
pub fn eltwise_as(
    op: Eltwise,
    a: BlockOperand<'_>,
    b: Option<BlockOperand<'_>>,
    c: Option<BlockOperand<'_>>,
    twin: Option<&DramTensor>,
    out: Option<Elem>,
) -> Result<Option<TileOp>> {
    eltwise_spread(op, a, b, c, [0, 0], twin, out)
}

/// [`eltwise_as`] where `b` or `c` may be a **column-block** operand (`spread[0]` for `b`,
/// `spread[1]` for `c`; `0` for an operand of `a`'s shape): `tensor::spread_cols`'s layout of a
/// `[rows, k]` tensor beside `a` of `[rows, k by 32]`, each of its tiles read beside `by` of `a`'s
/// tiles of one tile row ([`Dim::Blocks`]), every datum of a row of it the value that row's block
/// takes. The program is the same-shape one: only which tile is read beside each of `a`'s
/// changes, so the op is bit for bit the same op over the operand spread to `a`'s shape -- `x
/// [rows, k, w] (op) s [rows, k, 1]` with `x` stored `[rows, k w]`. FP32 operands, whole tiles
/// of `a`, the column-block operand whole.
pub fn eltwise_spread(
    op: Eltwise,
    a: BlockOperand<'_>,
    b: Option<BlockOperand<'_>>,
    c: Option<BlockOperand<'_>>,
    spread: [usize; 2],
    twin: Option<&DramTensor>,
    out: Option<Elem>,
) -> Result<Option<TileOp>> {
    let what = "an element-wise op's block";
    let spread_b = b.as_ref().map_or(0, |_| spread[0]);
    let spread_c = c.as_ref().map_or(0, |_| spread[1]);
    for (x, by) in [(b.as_ref(), spread_b), (c.as_ref(), spread_c)] {
        if let Some(x) = x.filter(|_| by > 0) {
            check_column_blocks(&a, x, by)?;
        }
    }
    let reads: Vec<crate::graph::Declared> = [
        Some(a.tensor),
        b.as_ref().map(|b| b.tensor),
        c.as_ref().map(|c| c.tensor),
    ]
    .into_iter()
    .flatten()
    .map(crate::graph::Declared::of_tensor)
    .collect();
    let writes: Vec<crate::graph::Declared> = twin
        .into_iter()
        .map(crate::graph::Declared::of_tensor)
        .collect();
    let (ra, rb, rc) = (
        a.tensor_ref(what)?,
        b.map(|b| b.tensor_ref(what)).transpose()?,
        c.map(|c| c.tensor_ref(what)).transpose()?,
    );
    // A column-block operand stands as `a`'s shape for what reads only shapes and types: the
    // operand spread to `a`'s shape is what the op computes over.
    let stand_in = |x: BlockOperand<'_>, by: usize| match by {
        0 => x.shape_only(),
        _ => a.shape_only(),
    };
    let (b, c) = (
        b.map(|b| stand_in(b, spread_b)),
        c.map(|c| stand_in(c, spread_c)),
    );
    let a = a.shape_only();
    let (a, b, c) = (&a, b.as_ref(), c.as_ref());
    let (kind, bcast) = tensor::broadcast_of(op, a, b)?;
    if (spread_b > 0 || spread_c > 0) && bcast != Broadcast::None {
        return Err(TensorError::Shape(format!(
            "element-wise {kind:#x} with {bcast:?} and a column-block operand"
        )));
    }
    // A chain with a row sum: its operands' rows checked (`tensor::reduction_rows`), its result
    // the tile row's one row.
    let reduction = crate::sfpu::chain::get(kind).and_then(|ch| ch.reduces());
    if let Some(r) = &reduction {
        let all: Vec<&DramTensor> = [Some(a), b, c].into_iter().flatten().collect();
        tensor::reduction_rows(r, &all)?;
    }
    let out_rows = if reduction.is_some() { 1 } else { a.rows };
    let formats = tensor::eltwise_formats_as(
        kind,
        &[Some(a), b, c].into_iter().flatten().collect::<Vec<_>>(),
        out,
    )?;
    let op = Eltwise { kind, ..op };
    if kind.divides() {
        return Err(TensorError::Shape(
            "integer division reads whole tensors, not blocks".into(),
        ));
    }
    let Some((operands, _)) = crate::sfpu::ops::program_for(kind, [op.scalar, op.scalar2], bcast)
    else {
        return Ok(None);
    };
    if formats.input.packed() && crate::sfpu::kernel::widened_rows(operands).is_none() {
        return Err(TensorError::Shape(format!(
            "element-wise {kind:#x} on BF16 operands with {bcast:?}: no BF16 form (widen them)"
        )));
    }
    check_third_operand(kind, operands, a, c, reduction.is_some())?;
    let out_elem = tensor::result_elem(op.kind, formats);
    if let Some(twin) = twin {
        check_twin(twin, a, out_rows, out_elem)?;
    }
    let mut accesses = vec![tiles(ra, SAME, a.elem)];
    if let (Some(rb), Some(b)) = (rb, b) {
        let map = match spread_b {
            0 => broadcast_map(bcast, b),
            by => column_blocks(by),
        };
        accesses.push(tiles(rb, map, b.elem));
    }
    if let (Some(rc), Some(c)) = (rc, c) {
        let map = match spread_c {
            0 => SAME,
            by => column_blocks(by),
        };
        accesses.push(tiles(rc, map, c.elem));
    }
    // Placed when the op is built (`TileOp::build`).
    let mut results = vec![tiles(Default::default(), SAME, out_elem)];
    if let Some(twin) = twin {
        results.push(Access {
            layout: twin_layout(twin, a.rows)?,
            ..results[0].clone()
        });
    }
    Ok(Some(TileOp {
        domain: vec![Iter::parallel(a.rows), Iter::parallel(a.cols)],
        operands: accesses,
        results,
        body: Box::new(Sfpu {
            op,
            bcast,
            operands,
            rows: tensor::eltwise_rows(op.kind, a.rows),
            formats,
        }),
        ahead: Vec::new(),
        share: None,
        out: ([out_rows, a.cols], out_elem),
        reads,
        writes,
    }))
}

/// Item `[i, j]` reads tile `[i, j]`.
const SAME: TileMap = TileMap {
    rows: Dim::Iter {
        iter: 0,
        wrap: None,
    },
    cols: Dim::Iter {
        iter: 1,
        wrap: None,
    },
};

/// An edge read or written in whole tiles.
fn tiles(at: TensorRef, map: TileMap, elem: Elem) -> Access {
    Access {
        layout: Layout::Tiles(at),
        map,
        elem,
        live_rows: false,
    }
}

/// The map of a column-block operand: a tile beside each `by` of `A`'s.
fn column_blocks(by: usize) -> TileMap {
    TileMap {
        rows: Dim::Blocks { by },
        cols: Dim::Fixed,
    }
}

/// The map of a `b` broadcast to `A`'s shape.
fn broadcast_map(bcast: Broadcast, b: &DramTensor) -> TileMap {
    match bcast {
        Broadcast::None => SAME,
        Broadcast::Row => TileMap {
            rows: Dim::Fixed,
            ..SAME
        },
        Broadcast::Col => TileMap {
            cols: Dim::Fixed,
            ..SAME
        },
        Broadcast::Block => TileMap {
            rows: Dim::Iter {
                iter: 0,
                wrap: Some(b.grid()[0]),
            },
            ..SAME
        },
    }
}

/// Refuse `x` as a column-block operand of `by` tiles a block beside `a` ([`eltwise_spread`]).
fn check_column_blocks(a: &BlockOperand<'_>, x: &BlockOperand<'_>, by: usize) -> Result<()> {
    let [rt, ct] = [a.dims[0].div_ceil(32), a.dims[1] / 32];
    let whole = x.at == [0, 0] && x.dims == [x.tensor.rows, x.tensor.cols];
    if a.dims[1] % 32 != 0
        || ct % by != 0
        || !whole
        || x.tensor.cols != 32
        || x.tensor.rows != rt * (ct / by) * 32
        || a.tensor.elem != Elem::F32
        || x.tensor.elem != Elem::F32
    {
        return Err(TensorError::Shape(format!(
            "a column-block operand [{}, {}] {:?} of {by}-tile blocks beside [{}, {}] {:?}: \
             FP32, whole tiles, a tile row for each block of each of the tile rows",
            x.tensor.rows, x.tensor.cols, x.tensor.elem, a.dims[0], a.dims[1], a.tensor.elem
        )));
    }
    Ok(())
}

/// Refuse a third operand the kind does not take, or the want of one it does. It has `A`'s shape,
/// but in a chain that `reduces`, whose rows are checked already; its type is checked with the
/// others' (`tensor::eltwise_formats_as`).
fn check_third_operand(
    kind: SfpuOp,
    operands: Operands,
    a: &DramTensor,
    c: Option<&DramTensor>,
    reduces: bool,
) -> Result<()> {
    let refusal = match (operands, c) {
        (Operands::Ternary, Some(c)) if !reduces && (c.rows, c.cols) != (a.rows, a.cols) => {
            format!(
                "a ternary op's third operand [{}, {}] for [{}, {}]",
                c.rows, c.cols, a.rows, a.cols
            )
        }
        (Operands::Ternary, None) => "a ternary op needs three operands".into(),
        (Operands::Ternary, Some(_)) | (_, None) => return Ok(()),
        (_, Some(_)) => format!("{kind:#x} takes no third operand"),
    };
    Err(TensorError::Shape(refusal))
}

/// Refuse a packed twin that is not the result of `out_rows` rows of `elem`: one row packed, or a
/// few stacked (`tensor::stack_rows`).
fn check_twin(twin: &DramTensor, a: &DramTensor, out_rows: usize, elem: Elem) -> Result<()> {
    if twin.elem != elem {
        return Err(TensorError::Shape(format!(
            "a packed {:?} twin for a {elem:?} result",
            twin.elem
        )));
    }
    let ct = a.grid()[1];
    let stacked = tensor::stack_height(out_rows)
        .filter(|_| tensor::twin_stacks(twin))
        .is_some_and(|rows| [twin.rows, twin.cols] == [32, 32 * (ct * rows).div_ceil(32)]);
    if !stacked && (out_rows, twin.rows, twin.cols) != (1, ct, 32) {
        return Err(TensorError::Shape(format!(
            "a packed twin [{}, {}] for a [{}, {}] result",
            twin.rows, twin.cols, a.rows, a.cols
        )));
    }
    Ok(())
}

/// How a twin of a result of `rows` rows lies.
fn twin_layout(twin: &DramTensor, rows: usize) -> Result<Layout> {
    if !tensor::twin_stacks(twin) {
        return Ok(Layout::PackedRow(twin.clone()));
    }
    Ok(Layout::StackedRows {
        stack: twin.clone(),
        rows: tensor::stack_height(rows)
            .ok_or_else(|| TensorError::Shape(format!("a stack of a result's {rows} rows")))?,
    })
}

/// `a (op) n` for `kind`, an operation with a number built in (`kind::MUL_SCALAR`), its number read
/// from `n` instead: bit for bit [`eltwise_as`] of `kind` with the number `n` holds, by programs that
/// are the same for every number. A run reads one of `n`'s tiles, once, beside its tiles of `a`. FP32 `a`:
/// a BF16 one is widened first. Refused for a kind whose number has to stay in its program
/// ([`SfpuOp::with_number_read`]).
pub fn eltwise_with_number(
    kind: SfpuOp,
    a: BlockOperand<'_>,
    n: &Number,
    out: Option<Elem>,
) -> Result<TileOp> {
    let Some(read) = kind.with_number_read() else {
        return Err(TensorError::Shape(format!(
            "element-wise {kind:#x} has no form that reads its number from a tensor"
        )));
    };
    let n = n.tensor();
    let formats = tensor::eltwise_formats_as(read, &[a.tensor, n], out)?;
    let elem = tensor::result_elem(read, formats);
    let any_copy = TileMap {
        rows: Dim::Fixed,
        cols: Dim::AnyOf { of: Number::COPIES },
    };
    let [rows, cols] = a.dims;
    Ok(TileOp {
        domain: vec![Iter::parallel(rows), Iter::parallel(cols)],
        operands: vec![
            tiles(
                a.tensor_ref("an element-wise op's block")?,
                SAME,
                a.tensor.elem,
            ),
            tiles(n.tensor_ref(), any_copy, n.elem),
        ],
        // Placed when the op is built (`TileOp::build`).
        results: vec![tiles(Default::default(), SAME, elem)],
        body: Box::new(Sfpu {
            op: Eltwise {
                kind: read,
                scalar: 0.0,
                scalar2: 0.0,
            },
            bcast: Broadcast::None,
            operands: Operands::Binary,
            rows: tensor::eltwise_rows(read, rows),
            formats,
        }),
        ahead: Vec::new(),
        share: None,
        out: ([rows, cols], elem),
        reads: [a.tensor, n]
            .map(crate::graph::Declared::of_tensor)
            .to_vec(),
        writes: Vec::new(),
    })
}

/// One SFPU program over a run of tiles (`sfpu::kernel`): the mover stages each operand's tiles,
/// the roles unpack them to `Dst`, run the kind's program and pack the results.
struct Sfpu {
    op: Eltwise,
    bcast: Broadcast,
    operands: Operands,
    /// The rows of each tile the program computes (`tensor::eltwise_rows`).
    rows: u32,
    /// FP32, or BF16 operands and result (`sfpu::kernel::Formats`; roadmap W1).
    formats: crate::sfpu::kernel::Formats,
}

impl Microkernel for Sfpu {
    fn lists(&self, _chunked: bool) -> [&'static str; 2] {
        ["sfpu gather", "sfpu scatter"]
    }

    fn group(&self, half: bool) -> Option<usize> {
        Some(tensor::sfpu_group(
            self.op,
            self.bcast,
            self.operands,
            half,
            self.formats,
        ))
    }

    fn needs(&self, at: &At<'_>) -> Result<Arc<Requirements>> {
        static MEMO: allocate::Declared<(usize, Operands)> =
            allocate::Declared::new("SFPU requirements");
        let &At::Run { len, .. } = at else {
            return Err(at.refused());
        };
        let operands = self.operands;
        Ok(MEMO.get_or_build((len, operands), || {
            Arc::new(crate::sfpu::kernel::requirements(len, operands))
        }))
    }

    fn code(&self, at: &At<'_>, l1: &Placed) -> Result<RunCode> {
        let &At::Run { len, half, held } = at else {
            return Err(at.refused());
        };
        // Only `B` is ever one tile a run (a column's broadcast, a number).
        let b_once = held.get(1).copied().unwrap_or(false);
        let run = tensor::SfpuRun {
            op: self.op.key(),
            bcast: self.bcast,
            operands: self.operands,
            len,
            half,
            rows: self.rows,
            b_once,
            formats: self.formats,
        };
        let (layout, programs) = run.programs(l1);
        Ok(RunCode {
            operands: [Some(layout.a_at), layout.b_at, layout.c_at],
            prior: None,
            out: layout.out_at,
            stride: 0,
            resident: None,
            mop: [None; 3],
            init: layout.init,
            programs,
            turning: None,
        })
    }
}

/// `a`'s datums converted between FP32 and BF16 (roadmap W1, native BF16 arithmetic): the SFPU
/// kernel's run of tiles, each BF16 tile widened into `Dst` as `bf16::expand` widens it (each FP32
/// one read as it is), its datums moved untouched (`Int32` loads and stores), and -- to BF16 --
/// rounded by the compress's quantize before a BF16 pack. Bit for bit `bf16::expand` and
/// `bf16::compress`, over runs of tiles a job, where those take a job a tile. `to` is F32 for a
/// BF16 `a`, BF16 for an F32 one. [`Bf16Rounding::TiesAway`] is for a product's sums alone: a NaN's
/// payload can carry into its sign.
pub fn cast(a: BlockOperand<'_>, to: impl Into<ResultAs>) -> Result<TileOp> {
    use crate::sfpu::kernel::{Formats, Out};
    let ResultAs {
        elem: to, rounding, ..
    } = to.into();
    let from = a.tensor.elem;
    let formats = match (from, to) {
        (Elem::BF16, Elem::F32) => Formats {
            input: crate::sfpu::kernel::Input::Bf16,
            out: Out::Fp32,
        },
        (Elem::F32, Elem::BF16) => Formats {
            input: crate::sfpu::kernel::Input::Fp32,
            out: match rounding {
                Bf16Rounding::TiesEven => Out::Bf16,
                // Rounded by the math below.
                Bf16Rounding::TiesAway => Out::Bf16Unrounded,
            },
        },
        _ => {
            return Err(TensorError::Shape(format!(
                "a cast from {from:?} to {to:?}: F32 and BF16 only"
            )))
        }
    };
    let ra = a.tensor_ref("a cast's block")?;
    let reads = vec![crate::graph::Declared::of_tensor(a.tensor)];
    let a = a.shape_only();
    Ok(TileOp {
        domain: vec![Iter::parallel(a.rows), Iter::parallel(a.cols)],
        operands: vec![tiles(ra, SAME, from)],
        results: vec![tiles(Default::default(), SAME, to)],
        body: Box::new(Cast { formats }),
        ahead: Vec::new(),
        share: None,
        out: ([a.rows, a.cols], to),
        reads,
        writes: Vec::new(),
    })
}

/// [`cast`]'s run of tiles: the SFPU kernel's roles over a raw copy of each tile, `A` to the
/// result's rows, rounded where the result is BF16: to even by the quantize, or away from zero by the
/// half added to the bits that the pack then cuts.
struct Cast {
    formats: crate::sfpu::kernel::Formats,
}

impl Cast {
    /// The math of one tile: every row group's bits moved from `A`'s rows to the result's.
    fn math(&self) -> crate::code::Code {
        use crate::sfpu::kernel::{Out, A_ROW, OUT_ROW};
        use crate::sfpu::{Format, LReg, Program};
        let half = self.formats.out == Out::Bf16Unrounded;
        let mut p = Program::new();
        if half {
            p.loadi_bits(LReg::L1, 0x8000);
        }
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Int32, A_ROW + o);
            if half {
                p.iadd(LReg::L1, LReg::L0);
            }
            p.store(LReg::L0, Format::Int32, OUT_ROW + o);
        });
        let copy = p.finish_code();
        match self.formats.out.quantized() {
            true => copy.then(crate::bf16::quantize_code(
                OUT_ROW,
                crate::sfpu::Scope::TILE,
            )),
            false => copy,
        }
    }
}

impl Microkernel for Cast {
    fn lists(&self, _chunked: bool) -> [&'static str; 2] {
        ["cast gather", "cast scatter"]
    }

    fn group(&self, half: bool) -> Option<usize> {
        // The looped roles are one tile's whatever the run (`sfpu::kernel::roles_looped`): the
        // arena alone bounds a run.
        let arena = if half {
            u64::from(crate::matmul::half())
        } else {
            crate::l1::arena().len()
        };
        Some(
            64.min(crate::sfpu::kernel::max_tiles_in(Operands::Unary, arena))
                .max(1),
        )
    }

    fn needs(&self, at: &At<'_>) -> Result<Arc<Requirements>> {
        static MEMO: allocate::Declared<(usize, Operands)> =
            allocate::Declared::new("unary SFPU requirements");
        let &At::Run { len, .. } = at else {
            return Err(at.refused());
        };
        Ok(MEMO.get_or_build((len, Operands::Unary), || {
            Arc::new(crate::sfpu::kernel::requirements(len, Operands::Unary))
        }))
    }

    fn code(&self, at: &At<'_>, l1: &Placed) -> Result<RunCode> {
        let &At::Run { len, half, .. } = at else {
            return Err(at.refused());
        };
        let layout = crate::sfpu::kernel::Layout::placed(len, Operands::Unary, l1);
        static KEPT: KeptPrograms<(usize, Option<u8>, Formats), Programs> =
            KeptPrograms::new("cast programs");
        let programs = KEPT.get_or_build((len, half, self.formats), &layout, |keep, k, layout| {
            let (_, _, formats) = *k;
            let math = Cast { formats }.math();
            keep.programs(crate::sfpu::kernel::roles_code_as(
                layout,
                Operands::Unary,
                &math,
                formats,
            ))
        });
        Ok(RunCode {
            operands: [Some(layout.a_at), None, None],
            prior: None,
            out: layout.out_at,
            stride: 0,
            resident: None,
            mop: [None; 3],
            init: layout.init,
            programs,
            turning: None,
        })
    }
}
