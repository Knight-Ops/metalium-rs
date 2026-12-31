//! What a [`Device`] puts on the wire, access by access: each transport call's BAR, offset, path and
//! bytes, in order, against a model written from the rules alone. A transfer is cut where its
//! addresses cross into the next window's worth, the window is pointed (three configuration dwords)
//! only where it does not already point there, and a fenced write reads back one dword.

use tt_device::tlb::{self, TlbConfig, WindowKind};
use tt_device::{Bar, ConfigOffset, Device, Result, Transport, Window};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tensix::L1_SIZE;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Path {
    Register,
    Bulk,
}

/// One transport call. A read's bytes are what the wire gave.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Access {
    Write(Path, Bar, u64, Vec<u8>),
    Read(Path, Bar, u64, usize),
}

#[derive(Default)]
struct Recorder {
    log: Vec<Access>,
}

/// What a read of the BAR byte at `offset` gives.
fn byte_at(offset: u64) -> u8 {
    (offset.wrapping_mul(0x9E37_79B9) >> 16) as u8
}

impl Recorder {
    fn read(&mut self, path: Path, bar: Bar, offset: u64, dst: &mut [u8]) {
        self.log.push(Access::Read(path, bar, offset, dst.len()));
        for (at, b) in (offset..).zip(dst) {
            *b = byte_at(at);
        }
    }

    fn write(&mut self, path: Path, bar: Bar, offset: u64, src: &[u8]) {
        self.log
            .push(Access::Write(path, bar, offset, src.to_vec()));
    }
}

impl Transport for Recorder {
    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.read(Path::Register, bar, offset, dst);
        Ok(())
    }

    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> Result<()> {
        self.write(Path::Register, bar, offset, src);
        Ok(())
    }

    fn bar_read_bulk(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.read(Path::Bulk, bar, offset, dst);
        Ok(())
    }

    fn bar_write_bulk(&mut self, bar: Bar, offset: u64, src: &[u8]) -> Result<()> {
        self.write(Path::Bulk, bar, offset, src);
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

/// The calls the rules ask for, for transfers through one window.
struct Model {
    index: u16,
    kind: WindowKind,
    /// The tile and window-sized piece of its addresses the window points at.
    at: Option<(NocCoord<Noc0>, u64)>,
    log: Vec<Access>,
}

impl Model {
    fn of(window: &Window) -> Self {
        Model {
            index: window.index(),
            kind: window.kind(),
            at: None,
            log: Vec::new(),
        }
    }

    /// The pieces of `[address, address + len)`: BAR offset and range of the caller's bytes.
    fn pieces(
        &mut self,
        tile: NocCoord<Noc0>,
        address: u64,
        len: usize,
        mut access: impl FnMut(Bar, u64, std::ops::Range<usize>) -> Access,
    ) {
        let size = self.kind.size();
        let mut done = 0;
        while done < len {
            let at = address + done as u64;
            let n = (size - at % size).min((len - done) as u64) as usize;
            let base = at / size * size;
            if self.at != Some((tile, base)) {
                let words = TlbConfig::unicast(base, tile).encode(self.kind).unwrap();
                let config = tlb::window_config_offset(self.index).unwrap();
                for (at, word) in (config..).step_by(4).zip(words) {
                    let word = word.to_le_bytes().to_vec();
                    let write = Access::Write(Path::Register, Bar::Bar0, at, word);
                    self.log.push(write);
                }
                self.at = Some((tile, base));
            }
            let offset = tlb::window_bar_offset(self.index).unwrap() + at % size;
            self.log
                .push(access(self.kind.bar(), offset, done..done + n));
            done += n;
        }
    }

    fn write(&mut self, path: Path, tile: NocCoord<Noc0>, address: u64, data: &[u8]) {
        self.pieces(tile, address, data.len(), |bar, at, r| {
            Access::Write(path, bar, at, data[r].to_vec())
        });
    }

    /// The bytes a read of the range gives, too.
    fn read(&mut self, path: Path, tile: NocCoord<Noc0>, address: u64, len: usize) -> Vec<u8> {
        let mut out = Vec::new();
        self.pieces(tile, address, len, |bar, at, r| {
            out.extend((at..at + r.len() as u64).map(byte_at));
            Access::Read(path, bar, at, r.len())
        });
        out
    }

    /// The read-back of a fenced write: the dword that holds its last byte.
    fn fence(&mut self, path: Path, tile: NocCoord<Noc0>, address: u64, len: usize) {
        if len > 0 {
            self.read(path, tile, (address + len as u64 - 1) & !3, 4);
        }
    }
}

fn tile(x: u8, y: u8) -> NocCoord<Noc0> {
    NocCoord::new(x, y).unwrap()
}

fn data(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 7 + len) as u8).collect()
}

/// The device's log since the last call against the model's, a difference by its place.
fn check(d: &mut Device<Recorder>, model: &mut Model, what: &str) {
    let got = std::mem::take(&mut d.transport().log);
    let want = std::mem::take(&mut model.log);
    if let Some(i) = (0..got.len().max(want.len())).find(|&i| got.get(i) != want.get(i)) {
        let shown = |a: Option<&Access>| {
            let mut s = format!("{a:?}");
            s.truncate(120);
            s
        };
        panic!(
            "{what}: access {i} of {} (model {}): {} for {}",
            got.len(),
            want.len(),
            shown(got.get(i)),
            shown(want.get(i))
        );
    }
}

/// Starts and lengths around window boundaries and dword boundaries.
fn ranges(size: u64) -> Vec<(u64, usize)> {
    let mut out = Vec::new();
    for start in [0, 1, 4, 0x1002, size - 17, size - 4, size - 1, size] {
        for len in [0, 1, 3, 4, 5, 8, 16, 21, 4096] {
            out.push((start, len));
        }
    }
    out
}

#[test]
fn every_path_sends_the_accesses_its_rules_ask_for() {
    for kind in [WindowKind::TwoMib, WindowKind::FourGib] {
        let mut d = Device::open(Recorder::default()).unwrap();
        let w = d.alloc_window(kind).unwrap();
        let mut m = Model::of(&w);
        let size = kind.size();
        for (n, (at, len)) in ranges(size).into_iter().enumerate() {
            // The tile changes at times, and so does which piece of its addresses is accessed.
            let t = tile(3 + (n / 2 % 2) as u8, 4);
            let bytes = data(len);
            let what = format!("{kind:?} {len} bytes at {at:#x}");

            d.write(&w, t, at, &bytes).unwrap();
            m.write(Path::Register, t, at, &bytes);
            check(&mut d, &mut m, &format!("write of {what}"));

            let mut back = vec![0; len];
            d.read(&w, t, at, &mut back).unwrap();
            assert_eq!(back, m.read(Path::Register, t, at, len), "{what}");
            check(&mut d, &mut m, &format!("read of {what}"));

            if at % 4 == 0 && len % 4 == 0 {
                d.write_fenced(&w, t, at, &bytes).unwrap();
                m.write(Path::Register, t, at, &bytes);
                m.fence(Path::Register, t, at, len);
                check(&mut d, &mut m, &format!("fenced write of {what}"));
            }
        }
        for at in [0, 0x104, size - 4, size] {
            d.write32(&w, tile(3, 4), at, 0xDEAD_BEEF).unwrap();
            m.write(Path::Register, tile(3, 4), at, &[0xEF, 0xBE, 0xAD, 0xDE]);
            check(&mut d, &mut m, "write32");
            let word = d.read32(&w, tile(5, 6), at).unwrap();
            let want = m.read(Path::Register, tile(5, 6), at, 4);
            assert_eq!(word.to_le_bytes(), want[..]);
            check(&mut d, &mut m, "read32");
            d.write32_fenced(&w, tile(5, 6), at, 7).unwrap();
            m.write(Path::Register, tile(5, 6), at, &[7, 0, 0, 0]);
            m.fence(Path::Register, tile(5, 6), at, 4);
            check(&mut d, &mut m, "write32_fenced");
        }
    }
}

#[test]
fn the_memory_paths_send_the_accesses_their_rules_ask_for() {
    for kind in [WindowKind::TwoMib, WindowKind::FourGib] {
        let mut d = Device::open(Recorder::default()).unwrap();
        let w = d.alloc_window(kind).unwrap();
        let mut m = Model::of(&w);
        for (n, (at, len)) in ranges(L1_SIZE - 4096).into_iter().enumerate() {
            let t = tile(3 + (n / 2 % 2) as u8, 4);
            let (bytes, mut back) = (data(len), vec![0; len]);
            if at + len as u64 > L1_SIZE {
                assert!(d.l1_write(&w, t, at, &bytes).is_err());
                assert!(d.transport().log.is_empty());
                continue;
            }
            d.l1_write(&w, t, at, &bytes).unwrap();
            m.write(Path::Bulk, t, at, &bytes);
            d.l1_read(&w, t, at, &mut back).unwrap();
            assert_eq!(back, m.read(Path::Bulk, t, at, len));
            d.l1_write_fenced(&w, t, at, &bytes).unwrap();
            m.write(Path::Bulk, t, at, &bytes);
            m.fence(Path::Bulk, t, at, len);
            check(&mut d, &mut m, &format!("L1, {len} bytes at {at:#x}"));
        }

        let channel = d.dram_grid(&w).unwrap().channel(1).unwrap();
        let ports: Vec<_> = (0..tt_isa::dram::PORTS)
            .filter_map(|p| channel.endpoint(Niu::Noc0, p))
            .collect();
        let home = channel.endpoint(Niu::Noc0, channel.cmfw_port()).unwrap();
        let mut spans = ranges(WindowKind::TwoMib.size());
        // Across three windows of 2 MiB, ragged at both ends.
        spans.push((WindowKind::TwoMib.size() - 5, (4 << 20) + 11));
        for (at, len) in spans {
            let (bytes, mut back) = (data(len), vec![0; len]);
            let range = channel.range(at, len as u64).unwrap();
            d.dram_write(&w, range, &bytes).unwrap();
            m.write(Path::Bulk, home, at, &bytes);
            for &port in &ports {
                m.fence(Path::Bulk, port, at, len);
            }
            d.dram_read(&w, range, &mut back).unwrap();
            assert!(back == m.read(Path::Bulk, home, at, len));
            check(&mut d, &mut m, &format!("GDDR, {len} bytes at {at:#x}"));
        }
    }
}

/// Two windows keep what each points at apart, and a freed one's is forgotten.
#[test]
fn each_window_is_pointed_on_its_own() {
    let mut d = Device::open(Recorder::default()).unwrap();
    let a = d.alloc_window(WindowKind::TwoMib).unwrap();
    let b = d.alloc_window(WindowKind::FourGib).unwrap();
    let (mut ma, mut mb) = (Model::of(&a), Model::of(&b));
    for (x, at) in [(3, 0x100), (3, 0x200), (4, 0x200), (3, 0x100)] {
        d.write32(&a, tile(x, 4), at, 1).unwrap();
        ma.write(Path::Register, tile(x, 4), at, &[1, 0, 0, 0]);
        check(&mut d, &mut ma, "the first window");
        d.read32(&b, tile(3, 4), at).unwrap();
        mb.read(Path::Register, tile(3, 4), at, 4);
        check(&mut d, &mut mb, "the second window");
    }
    d.free_window(a);
    let a = d.alloc_window(WindowKind::TwoMib).unwrap();
    assert_eq!(a.index(), ma.index);
    ma.at = None;
    d.read32(&a, tile(3, 4), 0x100).unwrap();
    ma.read(Path::Register, tile(3, 4), 0x100, 4);
    check(&mut d, &mut ma, "the first window again");
}

/// A range that leaves the address space is refused with nothing sent, however much of it fits.
#[test]
fn a_range_past_the_address_space_sends_nothing() {
    let mut d = Device::open(Recorder::default()).unwrap();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let long = data(3 << 20);
    for at in [u64::MAX - (1 << 20), u64::MAX - 7, u64::MAX] {
        assert!(d.write(&w, tile(3, 4), at, &long).is_err());
        assert!(d
            .read(&w, tile(3, 4), at, &mut vec![0; long.len()])
            .is_err());
        assert!(d.transport().log.is_empty(), "{at:#x}");
    }
}
