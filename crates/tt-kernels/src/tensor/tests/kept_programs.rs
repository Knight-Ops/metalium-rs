//! An op's programs are built once a process, whoever builds them: asked for again, the op names
//! the same allocations, which is what the session's stored programs are found by
//! (`session::programs`). One that builds them afresh has each encoded, checked and hashed again on
//! every call, a cost of the host's that no result shows.

use std::sync::Arc;

use tt_isa::dram::Dram;

use crate::sfpu::norm::Statistic;
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::Result;
use crate::tensor::select_add::select_add_rows_jobs;
use crate::tensor::work::{Job, Step, Work};
use crate::tensor::{self, BlockOperand, DramTensor, Elem};

/// The allocations the kernels of `jobs` name.
fn named(jobs: &[Job]) -> Vec<[usize; 2]> {
    let steps = jobs.iter().flatten();
    let kernels = steps.filter_map(|s| match s {
        // No loops is one key, whichever allocation carries it.
        Step::Kernel { roles, loops, .. } => Some([
            Arc::as_ptr(roles) as usize,
            match loops.iter().all(Vec::is_empty) {
                true => 0,
                false => Arc::as_ptr(loops) as usize,
            },
        ]),
        _ => None,
    });
    kernels.collect()
}

#[test]
fn an_op_asked_for_again_names_the_same_programs() {
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let mut of = |[rows, cols]: [usize; 2], elem| {
        DramTensor::alloc_elem(&mut alloc, rows, cols, elem).unwrap()
    };
    let mut tensor = |dims| of(dims, Elem::F32);
    let [x, cos, sin] = std::array::from_fn(|_| tensor([40, 192]));
    let [row, gamma] = std::array::from_fn(|_| tensor([1, 1024]));
    let packed = tensor([32, 32]);
    let scale = tensor([1, 192]);
    let short = tensor([3, 40]);
    let mask = tensor([3, 40]);
    let [table, rows] = [[64, 192], [5, 192]].map(&mut tensor);
    let ids = of([3, 6], Elem::I32);
    let [picked, positions] = std::array::from_fn(|_| of([5, 1], Elem::I32));
    let rms = Statistic::Rms { eps: 1e-5 };
    let clip = Statistic::L2Clip {
        eps: 1e-6,
        scale: 2.0,
        cap: 1.0,
    };
    let block = |t| BlockOperand::whole(t);
    type Op<'a> = (
        &'a str,
        Box<dyn Fn(&mut DramAlloc) -> Result<Vec<Job>> + 'a>,
    );
    let jobs = |w: Work| w.jobs;
    let ops: Vec<Op<'_>> = vec![
        (
            "rope",
            Box::new(|a| {
                tensor::rope_blocks(a, block(&x), block(&cos), block(&sin), 64, 8, Elem::F32)
                    .map(jobs)
            }),
        ),
        (
            "rope to BF16",
            Box::new(|a| {
                tensor::rope_blocks(a, block(&x), block(&cos), block(&sin), 64, 8, Elem::BF16)
                    .map(jobs)
            }),
        ),
        ("rms", Box::new(|a| tensor::sfpu_rms(a, &x, 1e-5).map(jobs))),
        (
            "rms of a packed row",
            Box::new(|a| tensor::sfpu_rms_packed(a, &packed, 1024, 1e-5).map(jobs)),
        ),
        (
            "rms norm of a packed row",
            Box::new(|a| {
                tensor::rms_divide(a, &row, &packed, Some(&gamma), 1e-5, 8, None, Elem::BF16)
                    .map(jobs)
            }),
        ),
        (
            "rms norm",
            Box::new(|a| {
                tensor::row_statistic_apply(a, &x, rms, Some(&scale), 4, Elem::F32).map(jobs)
            }),
        ),
        (
            "l2 clip",
            Box::new(|a| tensor::row_statistic_apply(a, &x, clip, None, 4, Elem::F32).map(jobs)),
        ),
        (
            "short softmax",
            Box::new(|a| {
                tensor::softmax_short_rows(a, &short, [Some(&mask), Some(&mask)], Some(0.5))
                    .map(jobs)
            }),
        ),
        (
            "pick and normalise",
            Box::new(|a| {
                tensor::pick_normalize_rows(a, &short, &ids, Some(1e-6), Some(2.0)).map(jobs)
            }),
        ),
        (
            "select-add",
            Box::new(|_| select_add_rows_jobs(&table, &picked, &positions, &rows, 4)),
        ),
    ];
    let mut alloc = DramAlloc::new(&Dram::FULL);
    for (what, op) in &ops {
        let mut ask = || {
            let _ = crate::l1::take_planned();
            let kernels = named(&op(&mut alloc).unwrap_or_else(|e| panic!("{what}: {e}")));
            (kernels, crate::l1::take_planned())
        };
        let (first, noted) = ask();
        let (again, noted_again) = ask();
        assert!(!first.is_empty(), "{what}: no kernel");
        assert_eq!(first, again, "{what}: programs built again");
        assert_eq!(noted, noted_again, "{what}: other L1 noted for the op");
    }
}
