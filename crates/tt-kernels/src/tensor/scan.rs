//! Inclusive scans down a matrix's rows.

use tt_isa::dm::record;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{Step, Work};
use super::DramTensor;
use crate::code::Programs;
use crate::memo::KeptPrograms;
use crate::sfpu::kernel;
use crate::sfpu::scan::ScanOp;

/// The programs of a scan's `first` tile row, or of one that continues the row above, over one tile in
/// the arena at `layout`.
fn scan_programs(op: ScanOp, first: bool, layout: &kernel::Layout) -> Programs {
    use kernel::Operands;
    static KEPT: KeptPrograms<(ScanOp, bool), Programs> = KeptPrograms::new("scan programs");
    KEPT.get_or_build((op, first), layout, |keep, &(op, first), layout| {
        let operands = if first {
            Operands::Unary
        } else {
            Operands::Binary
        };
        let math = crate::sfpu::scan::program(op, first);
        keep.plain(kernel::roles(layout, operands, &math))
    })
}

/// Inclusive scan down matrix rows. Each column tile is a job, so its
/// continuations stay on one unit. A WAIT protects every prior-output reload.
pub fn sfpu_scan(alloc: &mut DramAlloc, a: &DramTensor, op: ScanOp) -> Result<Work> {
    use kernel::Operands;
    a.expect("a scan", op.elem())?;
    let [rt, ct] = a.grid();
    let first_layout =
        kernel::plan_layout(1, Operands::Unary).map_err(|e| TensorError::Shape(e.to_string()))?;
    let next_layout =
        kernel::plan_layout(1, Operands::Binary).map_err(|e| TensorError::Shape(e.to_string()))?;
    let first = scan_programs(op, true, &first_layout);
    let next = scan_programs(op, false, &next_layout);
    let out = DramTensor::alloc_elem(alloc, a.rows, a.cols, op.elem())?;
    let read = |tensor: &DramTensor, tile: usize, at: u64| {
        vec![
            [record::READ_RUN, tile as u32, 1, at as u32, 0, 0, 0, 0],
            tensor.tensor_ref().encode()[0],
            tensor.tensor_ref().encode()[1],
        ]
    };
    let mut jobs = Vec::new();
    for c in 0..ct {
        let mut steps = Vec::new();
        for r in 0..rt {
            let tile = r * ct + c;
            let layout = if r == 0 { &first_layout } else { &next_layout };
            let mut gather = read(a, tile, layout.a_at);
            if r > 0 {
                gather.insert(0, [tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                gather.extend(read(&out, tile - ct, layout.b_at.expect("continuation B")));
            }
            steps.push(Step::List {
                what: "scan gather",
                entries: gather,
            });
            let programs = if r == 0 { &first } else { &next };
            steps.push(Step::kernel(programs.clone(), layout.init.clone(), None));
            steps.push(Step::List {
                what: "scan scatter",
                entries: vec![
                    [
                        record::WRITE_RUN,
                        tile as u32,
                        1,
                        layout.out_at as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    out.tensor_ref().encode()[0],
                    out.tensor_ref().encode()[1],
                ],
            });
        }
        jobs.push(steps);
    }
    let mut desc = crate::graph::OpDesc::new("scan", [a], [&out]);
    if rt > 1 {
        // Each tile row after the first reloads the row before it.
        desc = desc.reading(&out);
    }
    Ok(Work { out, jobs, desc })
}
