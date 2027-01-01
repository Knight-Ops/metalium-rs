//! Where a thread's layouts are planned (`tt_kernels::l1::arena`) once a capture that narrowed the arena
//! is gone: the whole of `DATA`, however it went, and the capture's own arena as long as it is open.

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Once;

use tt_device::{Bar, ConfigOffset, Device, HostMemory, Transport};
use tt_dummy::transport::DummyTransport;
use tt_dummy::Fixture;
use tt_isa::l1::DATA;
use tt_isa::noc::ChipId;
use tt_kernels::l1;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Reuse, TensorError};
use tt_kernels::trace::{TraceError, TraceId};

thread_local! {
    /// The writes left before the card panics, if it is to.
    static ARMED: Cell<Option<u32>> = const { Cell::new(None) };
}

/// The dummy card, which panics once where it is told to ([`ARMED`]).
struct Faulty(DummyTransport);

impl Transport for Faulty {
    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        self.0.bar_read(bar, offset, dst)
    }
    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        match ARMED.get() {
            Some(0) => {
                ARMED.set(None);
                panic!("the card's fault");
            }
            Some(n) => ARMED.set(Some(n - 1)),
            None => (),
        }
        self.0.bar_write(bar, offset, src)
    }
    fn config_read32(&mut self, offset: ConfigOffset) -> tt_device::Result<u32> {
        self.0.config_read32(offset)
    }
    fn host_memory(&mut self, len: usize) -> tt_device::Result<Box<dyn HostMemory>> {
        self.0.host_memory(len)
    }
    fn tick(&mut self, n: u32) {
        self.0.tick(n);
    }
    fn is_simulated(&self) -> bool {
        self.0.is_simulated()
    }
    fn chip(&self) -> ChipId {
        self.0.chip()
    }
}

type Card = Session<Faulty>;

/// What the captures here keep at the top of `DATA`.
const REGION: u64 = 64 << 10;

fn session() -> Card {
    // A dummy's times are no card's: with the caches on, the blocks a test here measures would be kept where a card
    // looks for its own, and the next run would find them there and measure nothing.
    static NO_CACHES: Once = Once::new();
    NO_CACHES.call_once(|| std::env::set_var("TT_CACHE", "0"));
    let f = Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap();
    let dev = Device::open(Faulty(tt_dummy::transport(&f, 0).unwrap())).unwrap();
    let count = TileChoice::Count(4);
    let mut s = Session::open(dev, tt_firmware_images::ROLES, count, |_, _| Ok(None)).unwrap();
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
    s.set_trace_arena(false);
    s
}

/// A capture of no op is refused as it ends, and is over.
fn empty(ended: Result<TraceId, TensorError>) {
    assert!(matches!(ended, Err(TensorError::Trace(TraceError::Empty))));
}

/// The end of the arena this thread plans in.
fn end() -> u64 {
    l1::arena().end
}

/// A session dropped with its capture open (a test that failed inside one, on a thread that goes
/// on) takes the arena it kept with it.
#[test]
fn a_session_dropped_in_a_capture_leaves_the_thread_the_whole_arena() {
    let mut s = session();
    s.set_l1_region(REGION);
    s.begin_trace().unwrap();
    assert_eq!(end(), DATA.end - REGION, "the capture's own");
    drop(s);
    assert_eq!(end(), DATA.end);
}

/// A capture begun on this thread and ended on another leaves nothing here for the next session.
#[test]
fn a_capture_ended_on_another_thread_is_over_here_for_the_next_session() {
    let mut s = session();
    s.set_l1_region(REGION);
    s.begin_trace().unwrap();
    assert_eq!(end(), DATA.end - REGION, "the capture's own");
    std::thread::scope(|t| {
        t.spawn(move || {
            s.claim_thread();
            assert_eq!(end(), DATA.end - REGION, "claimed with its capture");
            empty(s.end_trace());
            assert_eq!(end(), DATA.end);
        });
    });
    let _next = session();
    assert_eq!(end(), DATA.end);
}

/// Another session opened beside an open capture leaves it its arena, and dropped, too.
#[test]
fn a_session_opened_and_dropped_beside_a_capture_leaves_it_its_arena() {
    let mut s = session();
    s.set_l1_region(REGION);
    s.begin_trace().unwrap();
    drop(session());
    assert_eq!(end(), DATA.end - REGION);
    let mut other = session();
    other.claim_thread();
    assert_eq!(end(), DATA.end, "the other's");
    drop(other);
    s.claim_thread();
    assert_eq!(end(), DATA.end - REGION, "claimed again");
    empty(s.end_trace());
    assert_eq!(end(), DATA.end);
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

/// Wherever a panic leaves a measurement, the session has the capture that was paused for it, which
/// refuses to end as a trace, and the thread that capture's arena.
#[test]
fn a_panic_in_a_paused_capture_leaves_the_capture_and_its_arena() {
    /// Between two panics tried, and the last: past the first candidates' captures.
    const EVERY: usize = 7;
    const LAST: u32 = 700;
    let mut paused = 0;
    for writes in (0..LAST).step_by(EVERY) {
        let mut s = session();
        let x = s.upload(&vec![1.0; 256 * 256], 256, 256).unwrap();
        let w = s.upload(&vec![1.0; 256 * 1024], 256, 1024).unwrap();
        s.set_l1_region(REGION);
        s.begin_trace().unwrap();
        let begun = s.probe_captures();
        ARMED.set(Some(writes));
        let ran = catch_unwind(AssertUnwindSafe(|| measured(&mut s, &x, &w).map(drop)));
        ARMED.set(None);
        assert!(ran.is_err(), "write {writes} is past the measurement");
        paused += u32::from(s.probe_captures() > begun);
        assert!(s.capturing() && s.capture_failed(), "write {writes}");
        assert_eq!(end(), DATA.end - REGION, "a panic at write {writes}");
        assert!(s.end_trace().is_err(), "write {writes}");
        assert_eq!(end(), DATA.end, "a panic at write {writes}, ended");
    }
    assert!(paused > 0, "no panic met a candidate's capture");
}
