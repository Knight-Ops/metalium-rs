//! Rotary position embedding as one op.

use tt_isa::dm::TILE_SLOT;
use tt_isa::l1::SLOT_BYTES;

use super::alloc::DramAlloc;
use super::eltwise::{eltwise_rows, f32_result_formats, result_elem, BlockOperand};
use super::error::{Result, TensorError};
use super::programs::{placed_run, RowsOp, RunSlots};
use super::work::{runs, Chain, Step, Work};
use super::{DramTensor, Elem};
use crate::job::{read_part, read_run, slot, write_run};
use crate::sfpu::kernel::Formats;

/// Rotary position embedding in the rotate-half layout, as one op: `x cos + rotate(x) sin`.
/// `rotate(x)` is each head's halves swapped, read as `x`'s own tiles at the swapped place: no copy.
#[derive(Clone, Copy)]
pub struct Rope<'a> {
    /// The `[rows, cols]` block, its columns heads of `head` columns each.
    pub x: BlockOperand<'a>,
    /// Laid out as `x` is: each head's table row.
    pub cos: BlockOperand<'a>,
    /// Laid out as `x` is, carrying `rotate_half`'s sign.
    pub sin: BlockOperand<'a>,
    /// A head's columns, whose half is whole tiles.
    pub head: usize,
    /// The result's type: `Elem::BF16` rounds the sum once in `Dst` and packs it BF16 (a BF16 KV
    /// cache's keys), bit for bit the F32 result narrowed.
    pub out: Elem,
    /// Where the result is written, if not into a new tensor: a tensor the caller holds or a column
    /// view of one (`DramTensor::cols_view`), of `x`'s dims and the element `out`. Tensor
    /// parallelism's RoPE on each card's heads writes its columns of a whole-width tensor so
    /// (`docs/guide/multi-card.md`). The work's `out` then owns none of its slots.
    pub into: Option<&'a DramTensor>,
}

impl Rope<'_> {
    /// Each job is two kernels on its run of tiles, `MUL` then `MUL_ADD` (`c + a b`, two roundings):
    /// bit for bit the product, the product and the sum.
    pub fn work(self, alloc: &mut DramAlloc, units: usize) -> Result<Work> {
        use crate::sfpu::ops::kind_sfpu;
        let Rope {
            x,
            cos,
            sin,
            head,
            out,
            into,
        } = self;
        let last = f32_result_formats("RoPE's result", out)?;
        let [rows, cols] = x.dims;
        if head == 0 || head % 64 != 0 || cols % head != 0 || [cos.dims, sin.dims] != [x.dims; 2] {
            return Err(TensorError::Shape(format!(
                "RoPE over [{rows}, {cols}] in heads of {head}: halves of whole tiles, tables of x's \
                 shape"
            )));
        }
        for t in [x.tensor, cos.tensor, sin.tensor] {
            t.expect("RoPE", Elem::F32)?;
        }
        let what = "a RoPE operand";
        let (rx, rc, rs) = (
            x.tensor_ref(what)?,
            cos.tensor_ref(what)?,
            sin.tensor_ref(what)?,
        );
        let shape = x.shape_only();
        let [rt, ct] = shape.grid();
        let (dt, half) = (head / 32, head / 64);
        let live = eltwise_rows(kind_sfpu::MUL_ADD, rows);
        // A run's six slots a tile ([`run_slots`]).
        let group = (((crate::l1::arena().len() / TILE_SLOT) as usize) / 6).min(64);
        let elem = result_elem(kind_sfpu::MUL_ADD, last);
        let out = match into {
            Some(t) => {
                if [t.rows, t.cols] != [rows, cols] || t.elem != elem {
                    return Err(TensorError::Shape(format!(
                        "RoPE's [{rows}, {cols}] {elem:?} result into a [{}, {}] {:?} tensor",
                        t.rows, t.cols, t.elem
                    )));
                }
                t.alias()
            }
            None => DramTensor::alloc_elem(alloc, rows, cols, elem)?,
        };
        let ro = out.tensor_ref();
        let mut jobs = Vec::new();
        for run in runs(rt * ct, units, group) {
            let len = run.len();
            let [x_at, c_at, r_at, s_at, _, o_at] = run_slots(len);
            let [product, sum] = run_kernels(len, live, last)?;
            let read = |r, at| read_run(r, run.clone(), ct, at);
            let mut gather = [read(&rx, x_at), read(&rc, c_at), read(&rs, s_at)].concat();
            // `rotate(x)`'s tile `n` is `x`'s tile across the head's halves.
            for (n, t) in run.clone().enumerate() {
                let (i, j) = (t / ct, t % ct);
                let (h, k) = (j / dt, j % dt);
                let src = x
                    .tensor
                    .tile(x.at[0] / 32 + i, x.at[1] / 32 + h * dt + (k + half) % dt);
                gather.push(read_part(src, 0..SLOT_BYTES, n, slot(r_at, n)));
            }
            let mut job = Chain::after("rope gather", gather);
            job.then("rope product", product);
            job.then_between(["rope product", "rope sum"], sum);
            jobs.push(job.written_by("rope scatter", write_run(o_at, &ro, run).to_vec()));
        }
        let desc = crate::graph::OpDesc::new("rope", [x.tensor, cos.tensor, sin.tensor], [&out]);
        Ok(Work { out, jobs, desc })
    }
}

/// Where a run of `len` tiles has `x`, `cos`, `rotate(x)`, `sin`, the product and the result.
fn run_slots(len: usize) -> [u32; 6] {
    std::array::from_fn(|k| slot(crate::l1::DATA_BASE, k * len))
}

/// The two kernels of a run of `len` tiles at [`run_slots`], `x cos` and `rotate(x) sin` added to
/// it, over `live` rows of each tile with the result as `last` says.
fn run_kernels(len: usize, live: u32, last: Formats) -> Result<[Step; 2]> {
    use crate::sfpu::ops::kind_sfpu;
    let [x_at, c_at, r_at, s_at, p_at, o_at] = run_slots(len);
    crate::l1::note_planned_top(slot(o_at, len).into());
    let op = |kind| RowsOp {
        rows: live,
        ..RowsOp::whole(kind)
    };
    let product = RunSlots::unary(len, x_at, p_at).by(c_at);
    let sum = RunSlots::unary(len, r_at, o_at).by(s_at).and(p_at);
    Ok([
        placed_run(op(crate::kind::MUL), product, Formats::FP32)?,
        placed_run(op(kind_sfpu::MUL_ADD), sum, last)?,
    ])
}
