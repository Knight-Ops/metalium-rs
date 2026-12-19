//! Step 356: a TLB window this process holds is one the driver will not hand to another process.
//!
//! Every process on a card configures its windows through the same array in BAR0, and the driver
//! arbitrates which process owns which index (`ALLOCATE_TLB`). A `Device` that took indices without
//! claiming them could be given away: `tt-smi -r` on the *other* card opens this one, the driver
//! hands it an index this process holds, and it retargets it. This process's shadow still says the
//! window points where it left it, so every read through it returns another address's words until
//! something forces a retarget. On 2026-12-18 that made four 512-row runs time out on lists the card
//! had finished (silicon-operating-notes, "Another process's window").
//!
//! A second driver handle on the same card stands in for that process (no `tt-smi` needed, and one
//! card's lock suffices):
//!
//! * a window the `Device` holds is never handed to it, and its reads stay right while the other
//!   handle claims and retargets windows of its own;
//! * the negative control: a `Device` over a transport that does not arbitrate (main before the fix)
//!   takes window 0 unclaimed, the other handle is given that index, retargets it at another tile,
//!   and the `Device`'s next read through it returns that tile's word.
//!
//! Silicon only: ttsim has no driver, and nothing else to share windows with.

#![cfg(feature = "silicon")]

use tt_device::tlb::WindowKind;
use tt_device::transport::{Bar, ConfigOffset, HostMemory, Transport};
use tt_device::{Device, Window};
use tt_isa::noc::ChipId;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kmd::Kmd;
use tt_tests::backend::{device_index, open, GATE_TILE};

const AT: u64 = tt_isa::l1::DATA.base + 0x1000;
const WORD_A: u32 = 0x5A17_C0DE;
const WORD_B: u32 = 0x0B0B_0B0B;

/// The gate tile, and another enabled tile in its row: where the other handle points its windows.
fn tiles<T: Transport>(d: &mut Device<T>) -> (NocCoord<Noc0>, NocCoord<Noc0>) {
    let (x, y) = GATE_TILE;
    let grid = tt_kernels::session::tensix_grid(d).unwrap();
    let other = grid
        .columns()
        .find(|&c| c != x)
        .expect("a second Tensix column");
    (
        NocCoord::new(x, y).unwrap(),
        NocCoord::new(other, y).unwrap(),
    )
}

/// Write each tile's word, then leave `w` pointing at the gate tile, as a held window would.
fn place<T: Transport>(d: &mut Device<T>, w: &Window, a: NocCoord<Noc0>, b: NocCoord<Noc0>) {
    d.write32(w, b, AT, WORD_B).unwrap();
    d.write32(w, a, AT, WORD_A).unwrap();
    assert_eq!(d.read32(w, a, AT).unwrap(), WORD_A);
}

#[test]
fn a_claimed_window_is_never_handed_to_another_process() {
    let mut d = open();
    let (a, b) = tiles(&mut d);
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    place(&mut d, &w, a, b);
    let other = Kmd::open(device_index()).unwrap();
    for _ in 0..16 {
        let r = other.allocate_tlb(WindowKind::TwoMib.size()).unwrap();
        assert_ne!(
            r.index,
            w.index() as u32,
            "the driver gave a held window to another handle"
        );
        other
            .configure_tlb_via_driver(r.index, 0, b.x() as u16, b.y() as u16, 0, 0)
            .unwrap();
        assert_eq!(d.read32(&w, a, AT).unwrap(), WORD_A, "a held window moved");
    }
}

/// main's transport before windows were claimed: [`Kmd`] with no arbitration.
struct Unarbitrated(Kmd);

impl Transport for Unarbitrated {
    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        self.0.bar_read(bar, offset, dst)
    }
    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        self.0.bar_write(bar, offset, src)
    }
    fn bar_read_bulk(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        self.0.bar_read_bulk(bar, offset, dst)
    }
    fn bar_write_bulk(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        self.0.bar_write_bulk(bar, offset, src)
    }
    fn config_read32(&mut self, offset: ConfigOffset) -> tt_device::Result<u32> {
        self.0.config_read32(offset)
    }
    fn host_memory(&mut self, len: usize) -> tt_device::Result<Box<dyn HostMemory>> {
        self.0.host_memory(len)
    }
    fn tick(&mut self, n: u32) {
        self.0.tick(n)
    }
    fn is_simulated(&self) -> bool {
        self.0.is_simulated()
    }
    fn chip(&self) -> ChipId {
        self.0.chip()
    }
}

#[test]
fn an_unclaimed_window_is_retargeted_under_its_shadow() {
    let mut d = Device::open(Unarbitrated(Kmd::open(device_index()).unwrap())).unwrap();
    let (a, b) = tiles(&mut d);
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    place(&mut d, &w, a, b);
    let other = Kmd::open(device_index()).unwrap();
    let mut given = Vec::new();
    let hit = (0..32).find_map(|_| {
        let r = other.allocate_tlb(WindowKind::TwoMib.size()).unwrap();
        given.push(r.index);
        (r.index == w.index() as u32).then_some(r.index)
    });
    let index = hit.unwrap_or_else(|| {
        panic!(
            "the driver never gave window {} away (gave {given:?})",
            w.index()
        )
    });
    other
        .configure_tlb_via_driver(index, 0, b.x() as u16, b.y() as u16, 0, 0)
        .unwrap();
    assert_eq!(
        d.read32(&w, a, AT).unwrap(),
        WORD_B,
        "the unclaimed window still read its own tile: the control did not reproduce the collision"
    );
}
