//! The memory a session's card reaches by DMA is not given back while a mover may still use it.

use std::ops::Range;
use std::sync::{Arc, Mutex};

use tt_device::{Bar, ConfigOffset, Device, HostMemory, Transport, TransportError};
use tt_dummy::transport::DummyTransport;
use tt_dummy::Fixture;
use tt_isa::noc::ChipId;
use tt_kernels::session::{Session, TileChoice};

/// What happened to the session's memory and its tiles, in order; and whether the card is gone.
#[derive(Clone, Default)]
struct Watch {
    events: Arc<Mutex<Vec<&'static str>>>,
    gone: Arc<Mutex<bool>>,
}

impl Watch {
    fn answer(&self) -> tt_device::Result<()> {
        match *self.gone.lock().unwrap() {
            true => Err(TransportError::Io(std::io::Error::other(
                "the card is gone",
            ))),
            false => Ok(()),
        }
    }
}

/// Notes `event` when dropped.
struct OnDrop(Watch, &'static str);

impl Drop for OnDrop {
    fn drop(&mut self) {
        self.0.events.lock().unwrap().push(self.1);
    }
}

struct WatchedMemory(Box<dyn HostMemory>, #[allow(dead_code)] OnDrop);

impl HostMemory for WatchedMemory {
    fn noc_address(&self) -> u64 {
        self.0.noc_address()
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    unsafe fn with_bytes(&mut self, range: Range<usize>, f: &mut dyn FnMut(&mut [u8])) {
        // SAFETY: this method's own contract.
        unsafe { self.0.with_bytes(range, f) }
    }
}

struct WatchedCard(DummyTransport, Watch);

impl Transport for WatchedCard {
    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        self.1.answer()?;
        self.0.bar_read(bar, offset, dst)
    }
    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        self.1.answer()?;
        self.0.bar_write(bar, offset, src)
    }
    fn config_read32(&mut self, offset: ConfigOffset) -> tt_device::Result<u32> {
        self.0.config_read32(offset)
    }
    fn host_memory(&mut self, len: usize) -> tt_device::Result<Box<dyn HostMemory>> {
        let freed = OnDrop(self.1.clone(), "memory freed");
        Ok(Box::new(WatchedMemory(self.0.host_memory(len)?, freed)))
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

/// A session on two tiles that has moved a tensor to the card by DMA, its lists still queued.
fn uploading(watch: &Watch) -> Session<WatchedCard> {
    let f = Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap();
    let card = tt_dummy::transport(&f, 0).unwrap();
    let dev = Device::open(WatchedCard(card, watch.clone())).unwrap();
    let images = tt_firmware_images::ROLES;
    let mut s = Session::open(dev, images, TileChoice::Count(2), |_, _| {
        Ok(Some(Box::new(OnDrop(watch.clone(), "tile held"))))
    })
    .unwrap();
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
    s.upload(&[1.0; 64 * 64], 64, 64).unwrap();
    s
}

#[test]
fn the_memory_goes_after_every_tile_is_held() {
    let watch = Watch::default();
    drop(uploading(&watch));
    let events = watch.events.lock().unwrap();
    assert_eq!(*events, ["tile held", "tile held", "memory freed"]);
}

/// A mover the host cannot stop may go on reading: the memory is never freed.
#[test]
fn memory_an_unheld_mover_may_use_is_kept() {
    let watch = Watch::default();
    let mut s = uploading(&watch);
    *watch.gone.lock().unwrap() = true;
    s.sync().unwrap_err();
    drop(s);
    assert_eq!(*watch.events.lock().unwrap(), ["tile held", "tile held"]);
}
