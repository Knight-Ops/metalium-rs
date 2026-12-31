//! What a replay asks of the host's allocator on every unit of a card, once the trace has been replayed
//! the same way before: a few allocations a unit, whatever the trace holds.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use tt_device::{Bar, ConfigOffset, Device, HostMemory, Transport};
use tt_dummy::transport::DummyTransport;
use tt_dummy::Fixture;
use tt_isa::noc::ChipId;
use tt_kernels::kind;
use tt_kernels::session::{check_replay_records, Session, Spread, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_kernels::trace::TraceId;

/// The system's allocator, counting what this thread's session asks of it.
struct Counting;

thread_local! {
    static ASKED: Cell<u64> = const { Cell::new(0) };
    /// Inside the dummy card, whose own memory is no part of the host's work.
    static IN_CARD: Cell<bool> = const { Cell::new(false) };
}

fn count() {
    // A thread allocates while its locals are torn down too, where there is nothing to count.
    let _ = IN_CARD.try_with(|card| {
        if !card.get() {
            let _ = ASKED.try_with(|n| n.set(n.get() + 1));
        }
    });
}

// SAFETY: every call is the system allocator's, with the caller's own arguments. Counting touches
// constant-initialised thread locals without a destructor, so it never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller keeps `GlobalAlloc::alloc`'s contract, which is the system's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` or `realloc` here, so from the system, with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        // SAFETY: as `dealloc`, and the caller keeps the contract for `size`.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn in_card<R>(f: impl FnOnce() -> R) -> R {
    IN_CARD.set(true);
    let r = f();
    IN_CARD.set(false);
    r
}

/// The dummy card, its own allocations not counted.
struct Uncounted(DummyTransport);

impl Transport for Uncounted {
    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        in_card(|| self.0.bar_read(bar, offset, dst))
    }
    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        in_card(|| self.0.bar_write(bar, offset, src))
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

/// How many allocations one replay of `id` makes, with those of the sync after it.
fn replay(s: &mut Session<Uncounted>, id: TraceId) -> u64 {
    let before = ASKED.get();
    s.replay(id).unwrap();
    s.sync().unwrap();
    ASKED.get() - before
}

fn op(kind: SfpuOp) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// A chain of distinct ops, each its own programs.
fn long(s: &mut Session<Uncounted>, x: &DramTensor) -> DramTensor {
    use kind_sfpu::{ABS, ATAN, COS, EXP, LOG, SIGMOID, SIN, SQRT, TANH};
    let mut sum = s.eltwise(op(ABS), x, None).unwrap();
    for k in [LOG, SQRT, EXP, TANH, SIGMOID, SIN, COS, ATAN] {
        let y = s.eltwise(op(k), x, None).unwrap();
        sum = s.eltwise(op(kind::ADD), &sum, Some(&y)).unwrap();
    }
    sum
}

/// Another trace's, of other programs.
fn short(s: &mut Session<Uncounted>, x: &DramTensor) -> DramTensor {
    let n = s.eltwise(op(kind_sfpu::NEG), x, None).unwrap();
    let r = s.eltwise(op(kind_sfpu::RECIP), &n, None).unwrap();
    s.eltwise(op(kind::MUL), &r, Some(x)).unwrap()
}

type Ops = fn(&mut Session<Uncounted>, &DramTensor) -> DramTensor;

fn trace(s: &mut Session<Uncounted>, x: &DramTensor, ops: Ops) -> (TraceId, DramTensor) {
    s.begin_trace().unwrap();
    let y = ops(s, x);
    (s.end_trace().unwrap(), y)
}

/// A replay copies none of the lists its trace keeps for each unit (its stream's calls, its programs and
/// the reads that put them back), and a list enqueued is written from bytes its mover keeps.
#[test]
fn a_replay_copies_no_list_of_its_trace() {
    // The check walks every replay beside its record, on copies of the caches.
    check_replay_records(false);
    let f = Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap();
    let dev = Device::open(Uncounted(tt_dummy::transport(&f, 0).unwrap())).unwrap();
    let mut s = Session::open(dev, tt_firmware_images::ROLES, TileChoice::All, |_, _| {
        Ok(None)
    })
    .unwrap();
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
    s.set_spread(Spread::All);
    let units = s.tiles().len() as u64;
    let x = s.upload(&vec![1.0; 512 * 1024], 512, 1024).unwrap();

    let (a, _ya) = trace(&mut s, &x, long);
    let bytes = {
        let feet = s.trace_footprint(a).unwrap();
        assert!(feet.iter().all(Option::is_some), "a runs on every unit");
        feet[0].as_ref().unwrap().program_bytes
    };
    let alone: Vec<u64> = (0..4).map(|_| replay(&mut s, a)).collect();

    // In a cache its programs and the other trace's do not fit together.
    s.release_trace(a).unwrap();
    s.limit_program_cache(bytes).unwrap();
    let (a, _ya) = trace(&mut s, &x, long);
    let (b, _yb) = trace(&mut s, &x, short);
    let put_back = s.mover_restored_bytes();
    let turns: Vec<u64> = (0..6)
        .flat_map(|_| [a, b].map(|id| replay(&mut s, id)))
        .collect();
    assert!(s.mover_restored_bytes() > put_back && s.moved_replays() > 0);
    s.release_trace(a).unwrap();
    s.release_trace(b).unwrap();

    // In one its own do not fit: its stream copies them.
    s.limit_program_cache((2 * bytes / 3).next_multiple_of(16))
        .unwrap();
    let (a, _ya) = trace(&mut s, &x, long);
    assert!(
        s.trace_footprint(a).unwrap()[0]
            .as_ref()
            .unwrap()
            .stream_restores
            > 0
    );
    let kept: Vec<u64> = (0..5).map(|_| replay(&mut s, a)).collect();
    assert!(s.kept_replays() > 0);

    let found = format!("{units} units: alone {alone:?}, in turns {turns:?}, kept {kept:?}");
    eprintln!("{found}");
    // None on any unit. Kept, the fences and free ranges each unit's cache is left with; in turns, what
    // finds the unit's record (its cache's contents listed and hashed once) and puts its cache as that
    // leaves it, whatever the programs it holds.
    assert!(alone.iter().all(|&n| n < units), "{found}");
    assert!(kept.last().is_some_and(|&n| n <= 3 * units), "{found}");
    assert!(turns[8..].iter().all(|&n| n <= 11 * units), "{found}");
    assert!(turns[8] <= 7 * units, "{found}");
    assert_eq!(turns[10..], turns[8..10], "{found}");
}
