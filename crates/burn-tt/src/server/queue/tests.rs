//! What queueing an op costs its caller.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use super::*;
use crate::server::engine::StagedOps;
use crate::server::{attach, unsupported, AttachGuard};

/// The system allocator, counting each thread's own allocations.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: every call goes to `System` unchanged; the count is a constant-initialized thread-local
// without a destructor, so it never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

struct Idle;

impl StagedOps for Idle {
    fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
        Err(unsupported())
    }
}
crate::engine_defaults!(Idle);

fn idle(device: TtDevice) -> AttachGuard {
    attach(device, |serve| {
        serve.serve(&mut Idle);
        Ok(())
    })
    .expect("an engine that opens nothing")
}

/// Queue `n` ops inside a named op, as the backend does: `(ns, allocations)` of each on this
/// thread.
fn cost_of(device: TtDevice, n: u32) -> (f64, f64) {
    let _op = crate::report::enter("queue_cost", true);
    let allocations = ALLOCATIONS.get();
    let t0 = Instant::now();
    for _ in 0..n {
        let (id, _) = submit(
            "queue_cost",
            device,
            [32, 32],
            move || format!("nothing {n}"),
            move |_, ids| {
                ids.healthy()
                    .map(|()| (BufferId::of_number(u64::from(n)), [32, 32]))
            },
        );
        crate::server::ids::forget(id);
    }
    let ns = t0.elapsed().as_nanos() as f64 / f64::from(n);
    let allocations = (ALLOCATIONS.get() - allocations) as f64 / f64::from(n);
    try_sync(device).expect("nothing failed");
    (ns, allocations)
}

/// A step queues thousands of ops, so what each costs is the step's host time: the box of the op's
/// own closure is its only allocation, beside the queue's, which holds many jobs in one.
#[test]
fn an_op_is_queued_in_one_allocation() {
    let device = TtDevice::new(u16::MAX - 8);
    let _attached = idle(device);
    // This thread's tables, and the shapes of the buffers named, have their size after this.
    cost_of(device, 2_000);
    let (_, allocations) = cost_of(device, 2_000);
    assert!(allocations < 1.1, "{allocations} allocations an op");
}

#[test]
#[ignore = "a measurement: run alone, with --release"]
fn queue_cost_medians() {
    let device = TtDevice::new(u16::MAX - 7);
    let _attached = idle(device);
    cost_of(device, 20_000);
    for round in 0..3 {
        let mut runs: Vec<(f64, f64)> = (0..41).map(|_| cost_of(device, 20_000)).collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (ns, allocations) = runs[runs.len() / 2];
        println!("round {round}: {ns:.0} ns and {allocations:.3} allocations an op (median of 41)");
    }
}
