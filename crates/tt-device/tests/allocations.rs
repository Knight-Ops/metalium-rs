//! Register accesses allocate nothing: polls and doorbells make them by the thousand.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use tt_device::tlb::WindowKind;
use tt_device::{Bar, ConfigOffset, Device, Result, Transport};
use tt_isa::noc::{Noc0, NocCoord};

/// The system's allocator, counting what each thread asks of it.
struct Counting;

thread_local! {
    static ASKED: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    // A thread allocates while its locals are torn down too, where there is nothing to count.
    let _ = ASKED.try_with(|n| n.set(n.get() + 1));
}

// SAFETY: every call is the system allocator's, with the caller's own arguments. Counting touches
// a constant-initialised thread local without a destructor, so it never allocates.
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

/// How many allocations `f` makes on this thread.
fn allocations(f: impl FnOnce()) -> u64 {
    let before = ASKED.get();
    f();
    ASKED.get() - before
}

/// Answers every access, and keeps nothing.
struct Quiet;

impl Transport for Quiet {
    fn bar_read(&mut self, _bar: Bar, _offset: u64, dst: &mut [u8]) -> Result<()> {
        dst.fill(0);
        Ok(())
    }

    fn bar_write(&mut self, _bar: Bar, _offset: u64, _src: &[u8]) -> Result<()> {
        Ok(())
    }

    fn config_read32(&mut self, _offset: ConfigOffset) -> Result<u32> {
        Ok(0xB140_1E52)
    }

    fn tick(&mut self, _n: u32) {}

    fn is_simulated(&self) -> bool {
        true
    }
}

#[test]
fn register_and_memory_accesses_allocate_nothing() {
    assert_eq!(allocations(|| drop(Box::new(1))), 1, "the count counts");

    let mut d = Device::open(Quiet).unwrap();
    let size = WindowKind::TwoMib.size();
    let data = vec![0x5A; 3 * size as usize];
    let mut back = data.clone();
    for kind in [WindowKind::TwoMib, WindowKind::FourGib] {
        let w = d.alloc_window(kind).unwrap();
        let tile = |x| NocCoord::<Noc0>::new(x, 4).unwrap();
        let made = allocations(|| {
            // The first accesses point a window that never was, the next ones move it.
            for (x, at) in [(3, 0x100), (3, 0x104), (4, 0x104), (3, size), (3, 0x100)] {
                d.read32(&w, tile(x), at).unwrap();
                d.write32(&w, tile(x), at, 7).unwrap();
                d.write32_fenced(&w, tile(x), at, 7).unwrap();
            }
            // Transfers cut at every window boundary, too.
            d.write(&w, tile(3), 0x102, &data).unwrap();
            d.read(&w, tile(3), 0x102, &mut back).unwrap();
            d.write_fenced(&w, tile(3), 0x104, &data).unwrap();
            d.l1_write_fenced(&w, tile(3), 0x105, &data[..4099])
                .unwrap();
        });
        assert_eq!(made, 0, "{kind:?}");
    }
}
