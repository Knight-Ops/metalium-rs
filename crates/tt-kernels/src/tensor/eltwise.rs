//! Element-wise SFPU ops: operands, broadcasts, formats and jobs.

use tt_isa::dm::record::{ReadRunFlags, TensorRef};
use tt_isa::dm::{record, TILE_DATA};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::matmul_dram::batched::block_ref;
use super::padding::Pad;
use super::work::{Step, Work};
use super::{DramTensor, Elem};
use crate::code::Programs;
use crate::memo::{KeptPrograms, Scalar};
use crate::sfpu::op_kind::SfpuOp;
use crate::tile_op::distribute::Overlap;

/// What an element-wise op ([`SfpuEltwise`]) computes: the operation (its constants are `crate::kind`'s,
/// `sfpu::ops::kind_sfpu`'s and `sfpu::approx::kind`'s), and its scalar where it takes one.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Eltwise {
    pub kind: SfpuOp,
    pub scalar: f32,
    /// A second immediate, for the kinds that take two (`CLAMP`'s bounds,
    /// `HARD_SIGMOID`'s slope and offset); `0.0` for the rest.
    pub scalar2: f32,
}

impl Eltwise {
    /// The kind, and the numbers the caller gives it, as parts of a key.
    pub(crate) fn key(self) -> (SfpuOp, Scalar, Scalar) {
        (self.kind, self.scalar.into(), self.scalar2.into())
    }
}

/// What an element-wise op is once its operands' shapes are read: its kind
/// (`ADD_ROW` is `ADD` with a row broadcast) and how `b` meets `a` -- the same
/// shape, one row (`[1, cols]`), one column (`[rows, 1]`) or a block of whole
/// tile rows repeated down `a`'s (`[R, cols]`, `R` a multiple of 32 dividing
/// `a`'s rows), the last three only for the kinds that take one
/// ([`SfpuOp::broadcasts`]). Refuses anything else.
pub fn broadcast_of(
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
) -> Result<(SfpuOp, crate::sfpu::ops::Broadcast)> {
    use crate::kind;
    use crate::sfpu::kernel::Operands;
    use crate::sfpu::ops::Broadcast;
    eltwise_formats(
        op.kind,
        &[Some(a), b].into_iter().flatten().collect::<Vec<_>>(),
    )?;
    let binary = op.kind.operands() != Operands::Unary;
    let shape = |t: &DramTensor| (t.rows, t.cols);
    if let Some(r) = crate::sfpu::chain::get(op.kind).and_then(|c| c.reduces()) {
        reduction_rows(&r, &[Some(a), b].into_iter().flatten().collect::<Vec<_>>())?;
        return Ok((op.kind, Broadcast::None));
    }
    match (binary, b) {
        (false, _) => Ok((op.kind, Broadcast::None)),
        (true, None) => Err(TensorError::Shape("a binary op needs two operands".into())),
        (true, Some(b)) if op.kind == kind::ADD_ROW => {
            if shape(b) == (1, a.cols) {
                Ok((kind::ADD, Broadcast::Row))
            } else {
                Err(TensorError::Shape(format!(
                    "[{}, {}] + row [{}, {}]",
                    a.rows, a.cols, b.rows, b.cols
                )))
            }
        }
        (true, Some(b)) if shape(b) == shape(a) => Ok((op.kind, Broadcast::None)),
        (true, Some(b)) if op.kind.broadcasts() && shape(b) == (1, a.cols) => {
            Ok((op.kind, Broadcast::Row))
        }
        (true, Some(b)) if op.kind.broadcasts() && shape(b) == (a.rows, 1) => {
            Ok((op.kind, Broadcast::Col))
        }
        (true, Some(b)) if op.kind.broadcasts() && block_repeats(a, b).is_some() => {
            Ok((op.kind, Broadcast::Block))
        }
        (true, Some(b)) => Err(TensorError::Shape(format!(
            "[{}, {}] and [{}, {}]: neither the same shape nor a row, a column or a block of whole \
             tile rows to broadcast",
            a.rows, a.cols, b.rows, b.cols
        ))),
    }
}

/// Checks the operands of a chain with a row sum (`sfpu::chain::Chain::reduces`), in order: as
/// wide as each other, those read before the sum `r.rows` rows, those read after it one row. Its
/// result is then one row (`[1, cols]`), the tile row's.
pub fn reduction_rows(r: &crate::sfpu::chain::Reduction, operands: &[&DramTensor]) -> Result<()> {
    let cols = operands[0].cols;
    for (k, t) in operands.iter().enumerate() {
        let want = if r.before[k] { r.rows as usize } else { 1 };
        if t.cols != cols || t.rows != want {
            return Err(TensorError::Shape(format!(
                "a row sum over {} rows: operand {k} is [{}, {}], not [{want}, {cols}]",
                r.rows, t.rows, t.cols
            )));
        }
    }
    Ok(())
}

/// How many times `b`'s rows repeat down `a`'s, if `b` is a [`Broadcast::Block`] of `a`: as
/// wide, at least two repeats, and its rows whole tiles (so a repeat never splits one).
///
/// [`Broadcast::Block`]: crate::sfpu::ops::Broadcast::Block
pub fn block_repeats(a: &DramTensor, b: &DramTensor) -> Option<usize> {
    (b.cols == a.cols && b.rows % 32 == 0 && b.rows > 0 && b.rows < a.rows && a.rows % b.rows == 0)
        .then(|| a.rows / b.rows)
}

/// The element type `kind`'s output has.
pub(crate) fn output_elem(kind: SfpuOp) -> Elem {
    kind.sig().out
}

/// How an element-wise op of `kind` holds its operands and its result, given them (roadmap W1,
/// native BF16 arithmetic; `sfpu::kernel::Formats`): FP32 when each operand is the type `kind`
/// takes; BF16 when every operand is BF16 and `kind` takes F32 alone, its result then BF16 where
/// `kind`'s is F32. A BF16 op computes the F32 op on its operands widened (`bf16::expand`) and
/// rounds its result once as `bf16::compress` does: bit for bit that composition. Refuses a BF16
/// operand beside another type, and one for a kind that takes another type.
pub(crate) fn eltwise_formats(
    kind: SfpuOp,
    operands: &[&DramTensor],
) -> Result<crate::sfpu::kernel::Formats> {
    use crate::sfpu::kernel::{Formats, Out};
    let name = || format!("element-wise op {kind:#x}");
    let sig = kind.sig();
    if !operands.iter().any(|t| t.elem == Elem::BF16) {
        for (t, &want) in operands.iter().zip(sig.inputs) {
            t.expect(&name(), want)?;
        }
        return Ok(Formats::FP32);
    }
    if let Some(&other) = sig.inputs.iter().find(|&&e| e != Elem::F32) {
        return Err(TensorError::Elem {
            op: format!("{} (BF16 operands; it takes {:?})", name(), sig.inputs),
            got: Elem::BF16,
            wants: other,
        });
    }
    for t in operands {
        t.expect(&format!("{} on BF16 operands", name()), Elem::BF16)?;
    }
    let out = match sig.out {
        Elem::F32 => bf16_result(),
        _ => Out::Fp32,
    };
    Ok(Formats {
        input: crate::sfpu::kernel::Input::Bf16,
        out,
    })
}

/// [`eltwise_formats`] with the result's element type asked for: `None` or the type the op makes
/// on `operands` take [`eltwise_formats`]' formats; BF16 for an op whose result is F32 on F32
/// operands rounds that result once, ties-even, in `Dst` before a BF16 pack (`bf16_result`): bit
/// for bit the F32 op and then `bf16::compress`'s narrowing, with no F32 result written between
/// (a norm's or an activation's output that a product reads as its BF16 `A`). Refuses any other.
pub(crate) fn eltwise_formats_as(
    kind: SfpuOp,
    operands: &[&DramTensor],
    out: Option<Elem>,
) -> Result<crate::sfpu::kernel::Formats> {
    use crate::sfpu::kernel::Formats;
    let formats = eltwise_formats(kind, operands)?;
    let natural = result_elem(kind, formats);
    match out {
        None => Ok(formats),
        Some(e) if e == natural => Ok(formats),
        Some(Elem::BF16) if natural == Elem::F32 && !formats.input.packed() => Ok(Formats {
            input: crate::sfpu::kernel::Input::Fp32,
            out: bf16_result(),
        }),
        Some(e) => Err(TensorError::Elem {
            op: format!("element-wise op {kind:#x} asked for a {e:?} result"),
            got: e,
            wants: natural,
        }),
    }
}

/// How the last kernel of `op`, which computes on FP32, makes its result where the caller asks for one
/// of `out`: FP32, or rounded once in `Dst` before a BF16 pack ([`bf16_result`]).
pub(crate) fn f32_result_formats(op: &str, out: Elem) -> Result<crate::sfpu::kernel::Formats> {
    use crate::sfpu::kernel::{Formats, Input};
    match out {
        Elem::F32 => Ok(Formats::FP32),
        Elem::BF16 => Ok(Formats {
            input: Input::Fp32,
            out: bf16_result(),
        }),
        other => Err(TensorError::Elem {
            op: op.into(),
            got: other,
            wants: Elem::F32,
        }),
    }
}

/// How a result asked for as BF16 is made: [`Out::Bf16`](crate::sfpu::kernel::Out::Bf16), or
/// what [`probe_bf16_result`] names for a gate.
pub(crate) fn bf16_result() -> crate::sfpu::kernel::Out {
    use crate::sfpu::kernel::Out;
    match PROBE_BF16_RESULT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Out::Bf16AsFp32,
        2 => Out::Fp32,
        3 => Out::Bf16Unrounded,
        _ => Out::Bf16,
    }
}

/// The element type of `kind`'s result held as `formats` says.
pub(crate) fn result_elem(kind: SfpuOp, formats: crate::sfpu::kernel::Formats) -> Elem {
    use crate::sfpu::kernel::Out;
    match formats.out {
        Out::Bf16 | Out::Bf16Unrounded => Elem::BF16,
        Out::Bfp8 => Elem::BFP8,
        Out::Fp32 | Out::Bf16AsFp32 => output_elem(kind),
    }
}

static PROBE_BF16_RESULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static PROBE_TILE_CASTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The F32 <-> BF16 conversions a job a tile (`bf16::expand`, `bf16::compress`) instead of the
/// SFPU kernel's runs (`tile_op::cast`): the oracle `step270_native_bf16` holds the runs to.
/// Gates only.
#[doc(hidden)]
pub fn probe_tile_casts(on: bool) {
    PROBE_TILE_CASTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn probing_tile_casts() -> bool {
    PROBE_TILE_CASTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// What an element-wise op on BF16 operands makes of an F32 kind's result, and a product asked
/// for a BF16 result (`Session::matmul_dram_as`), for gates only (`step270_native_bf16`): `Bf16` (the default, and the only form outside a gate);
/// `Bf16AsFp32`, rounded and packed as FP32, the simulator's form since ttsim refuses the BF16
/// pack (`PACR` mode 0x105); and the negative controls `Fp32` (not rounded) and `Bf16Unrounded`
/// (packed as BF16 without the quantize, which the packer truncates).
#[doc(hidden)]
pub fn probe_bf16_result(out: crate::sfpu::kernel::Out) {
    use crate::sfpu::kernel::Out;
    let v = match out {
        Out::Bf16 => 0,
        Out::Bf16AsFp32 => 1,
        Out::Fp32 => 2,
        Out::Bf16Unrounded => 3,
        Out::Bfp8 => panic!("BFP8 is no way to make a BF16 result"),
    };
    PROBE_BF16_RESULT.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Element-wise `a (op) b` -- or `a (op) scalar`, or a ternary op's `c` -- over whole tensors in GDDR,
/// on the SFPU.
#[derive(Clone, Copy)]
pub struct SfpuEltwise<'a> {
    pub op: Eltwise,
    pub a: &'a DramTensor,
    pub b: Option<&'a DramTensor>,
    pub c: Option<&'a DramTensor>,
    /// A one-row result is written here too, packed `[cols / 32, 32]` (`tensor::row_twins`).
    pub twin: Option<&'a DramTensor>,
    /// The result's element type where one is asked for ([`eltwise_formats_as`]).
    pub out: Option<Elem>,
}

impl<'a> SfpuEltwise<'a> {
    /// `op` of `a` alone, its result of the op's own type.
    pub fn new(op: Eltwise, a: &'a DramTensor) -> Self {
        SfpuEltwise {
            op,
            a,
            b: None,
            c: None,
            twin: None,
            out: None,
        }
    }

    /// Each run of tiles a job of three steps: the mover gathers the run's operands into L1
    /// (`record::READ_RUN`), the resident roles run the SFPU kernel over them
    /// (`crate::sfpu::kernel`), the mover scatters the outputs (`record::WRITE_RUN`). `None` when the
    /// op has no SFPU program.
    ///
    /// The programs are kept by op, scalar and run length, so a model's repeated ops reuse them, and
    /// so does the program cache.
    pub fn work(
        self,
        alloc: &mut DramAlloc,
        units: usize,
        overlap: Overlap,
    ) -> Result<Option<Work>> {
        let SfpuEltwise {
            op,
            a,
            b,
            c,
            twin,
            out,
        } = self;
        let (kind, bcast) = broadcast_of(op, a, b)?;
        if kind.divides() {
            if out.is_some_and(|e| e != output_elem(kind)) {
                return Err(TensorError::Shape(
                    "integer division makes its own type alone".into(),
                ));
            }
            return sfpu_divide(alloc, Eltwise { kind, ..op }, a, b, bcast).map(Some);
        }
        let whole = BlockOperand::whole;
        match crate::tile_op::eltwise_as(op, whole(a), b.map(whole), c.map(whole), twin, out)? {
            Some(mut tile_op) => tile_op.build(alloc, units, overlap).map(Some),
            None => Ok(None),
        }
    }
}

/// One operand of an element-wise op over blocks (`Session::eltwise_blocks`): the `dims` block of `tensor` whose
/// top-left element is `at`, read where it lies ([`block_fits`]: on tile
/// boundaries, ragged only at the tensor's own edge) -- a gate's columns of a
/// fused projection, a head's columns of `q`.
#[derive(Copy, Clone, Debug)]
pub struct BlockOperand<'a> {
    pub tensor: &'a DramTensor,
    pub at: [usize; 2],
    pub dims: [usize; 2],
}

impl<'a> BlockOperand<'a> {
    /// All of `t`.
    pub fn whole(t: &'a DramTensor) -> Self {
        BlockOperand {
            tensor: t,
            at: [0, 0],
            dims: [t.rows, t.cols],
        }
    }

    /// The block as a tensor of its own for what reads only its shape, type
    /// and padding (`broadcast_of`, `OpPadding::produces`): never for its
    /// slots, whose row stride is the parent's. Its padding is the parent's
    /// where the block is ragged (only ever at the parent's edge), and none
    /// where it is whole tiles.
    pub fn shape_only(&self) -> DramTensor {
        let (view, claim) = (self.tensor.placement.view(), self.tensor.claimed_pad());
        let t = DramTensor::over(view, self.dims, self.tensor.elem, claim);
        t.set_pad(claim);
        t
    }

    pub(crate) fn tensor_ref(&self, what: &str) -> Result<TensorRef> {
        block_ref(self.tensor, self.at, self.dims, what)
    }
}

/// The rows of each tile an element-wise op on a tensor of `rows` rows computes
/// ([`crate::sfpu::ops::code_for_rows`]): a single tile row's own rows (a decode step's `[1, W]`
/// activation is one of 32) where [`SfpuOp::row_limited_at`], else 32. Below 32 the
/// output's padding rows are whatever `Dst` held: `Pad::Undefined`.
pub fn eltwise_rows(kind: SfpuOp, rows: usize) -> u32 {
    if rows < 32 && kind.row_limited_at(rows as u32) {
        rows as u32
    } else {
        32
    }
}

/// Checked full-width integer division. The packer publishes canonical
/// domain flags; NC validates them before scattering, without host reads.
fn sfpu_divide(
    alloc: &mut DramAlloc,
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
    bcast: crate::sfpu::ops::Broadcast,
) -> Result<Work> {
    use crate::sfpu::{
        kernel,
        ops::{self, Broadcast},
    };
    use tt_isa::dm::words;
    if bcast == Broadcast::Block {
        return Err(TensorError::Shape(format!(
            "integer division {:#x} by a block of rows repeated: not implemented",
            op.kind
        )));
    }
    // Reserve C as an independent status buffer through Requirements. The
    // actual unary/binary role signature never gathers or unpacks a C input.
    let layout = kernel::plan_layout(1, kernel::Operands::Ternary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    static KEPT: KeptPrograms<(SfpuOp, Scalar, Scalar), Programs> =
        KeptPrograms::new("integer division programs");
    let programs = KEPT.get_or_build(op.key(), &layout, |keep, &(kind, a, b), layout| {
        let (operands, code) =
            ops::code_for(kind, [a.get(), b.get()], Broadcast::None).expect("integer division");
        let formats = kernel::Formats::FP32;
        keep.programs(kernel::roles_code_validated(
            layout, operands, &code, true, formats,
        ))
    });
    let out = DramTensor::alloc_elem(alloc, a.rows, a.cols, Elem::I32)?;
    let [rt, ct] = a.grid();
    let ra = a.tensor_ref().encode();
    let rb = b.map(|t| t.tensor_ref().encode());
    let ro = out.tensor_ref().encode();
    let b_at = layout.b_at.expect("divisor operand");
    let flags_at = layout.c_at.expect("declared domain status slots");
    let mut jobs = Vec::new();
    for tile in 0..rt * ct {
        let read = |at: u64, flags: ReadRunFlags, reference: [[u32; 8]; 2]| {
            vec![
                record::ReadRun {
                    first: tile as u32,
                    count: 1,
                    at: at as u32,
                    flags,
                    ct: ct as u32,
                    rt: 0,
                }
                .encode(),
                reference[0],
                reference[1],
            ]
        };
        let mut gather = read(layout.a_at, ReadRunFlags::empty(), ra);
        if let Some(rb) = rb {
            let flags = match bcast {
                Broadcast::None | Broadcast::Block => ReadRunFlags::empty(),
                Broadcast::Row => ReadRunFlags::BROADCAST_ROW,
                Broadcast::Col => ReadRunFlags::BROADCAST_COL,
            };
            gather.extend(read(b_at, flags, rb));
            if bcast == Broadcast::Row {
                // Materialize this one row within its local tile so the
                // long divide body can use the runner's compact row loop.
                for row in 1..32 {
                    for col in [0, 16] {
                        gather.push(
                            words::L1Copy {
                                op: words::CopyOp::Words,
                                src: (b_at + TILE_DATA + tt_isa::dm::face_index(0, col) as u64 * 4)
                                    as u32,
                                dst: (b_at
                                    + TILE_DATA
                                    + tt_isa::dm::face_index(row, col) as u64 * 4)
                                    as u32,
                                count: 16,
                                src_stride: 4,
                                dst_stride: 4,
                                reps: 0,
                                steps: words::RepSteps::NONE,
                            }
                            .encode(),
                        );
                    }
                }
            }
        }
        jobs.push(vec![
            Step::List {
                what: "integer division gather",
                entries: gather,
            },
            Step::kernel(programs.clone(), layout.init.clone(), None),
            Step::List {
                what: "checked integer division scatter",
                entries: vec![
                    words::CheckFlags {
                        slot: flags_at as u32,
                        rows: (a.rows - tile / ct * 32).min(32) as u32,
                        cols: (a.cols - tile % ct * 32).min(32) as u32,
                    }
                    .encode(),
                    record::WriteRun {
                        first: tile as u32,
                        count: 1,
                        at: layout.out_at as u32,
                        ct: 0,
                    }
                    .encode(),
                    ro[0],
                    ro[1],
                ],
            },
        ]);
    }
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::new("integer divide", [a].into_iter().chain(b), [&out]);
    Ok(Work { out, jobs, desc })
}
