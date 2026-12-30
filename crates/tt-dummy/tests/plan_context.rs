//! Where a thread's layouts are planned (`tt_kernels::l1::arena`) while a capture that narrowed the arena is
//! open.

use std::cell::Cell;

use tt_device::Device;
use tt_dummy::transport::DummyTransport;
use tt_dummy::Fixture;
use tt_isa::l1::DATA;
use tt_kernels::l1;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Reuse, TensorError};

type Card = Session<DummyTransport>;

/// What the captures here keep at the top of `DATA`.
const REGION: u64 = 64 << 10;

fn session() -> Card {
    let f = Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap();
    let dev = Device::open(tt_dummy::transport(&f, 0).unwrap()).unwrap();
    let count = TileChoice::Count(4);
    let mut s = Session::open(dev, tt_firmware_images::ROLES, count, |_, _| Ok(None)).unwrap();
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
    s.set_trace_arena(false);
    s
}

/// The end of the arena this thread plans in.
fn end() -> u64 {
    l1::arena().end
}

/// `x @ w` in a capture, its blocks not known yet: the capture is paused to measure them.
fn measured(s: &mut Card, x: &DramTensor, w: &DramTensor) -> Result<DramTensor, TensorError> {
    s.matmul_dram(x, w, (SrcRoute::Tf32FromFp32, Fidelity::HiFi4), 1 << 40)
}

thread_local! {
    /// The arena's end as each candidate's time is scored.
    static SCORED_AT: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
}

fn score(_: [usize; 3], _: Reuse, us: f64) -> f64 {
    let (low, high) = SCORED_AT.get().unwrap_or((u64::MAX, 0));
    SCORED_AT.set(Some((low.min(end()), high.max(end()))));
    us
}

/// Every candidate of a measurement is timed in the arena the product will plan in, not the first
/// trace of the first alone.
#[test]
fn a_measurement_keeps_the_arena_of_the_capture_it_pauses() {
    let mut s = session();
    let x = s.upload(&vec![1.0; 256 * 256], 256, 256).unwrap();
    let w = s.upload(&vec![1.0; 256 * 512], 256, 512).unwrap();
    s.set_l1_region(REGION);
    s.probe_block_scores(Some(score));
    s.begin_trace().unwrap();
    let y = measured(&mut s, &x, &w).unwrap();
    assert_eq!(end(), DATA.end - REGION, "the capture goes on in its own");
    s.end_trace().unwrap();
    s.free(y).unwrap();
    let kept = DATA.end - REGION;
    assert_eq!(SCORED_AT.get(), Some((kept, kept)), "scored in");
}
