//! The first use of a tile's hardware counters ([`tt_isa::perf`]).
//!
//! On the simulator: which of their registers it has, each read in a child of its own.
//!
//! On a card, four tests to run in this order, each only once the one before has passed: read, arm and
//! stop, select, read while counting. One tile, whose cores are left as they are. They are ignored, so
//! that nothing but a deliberate run touches these registers:
//!
//! ```text
//! cargo xtask silicon --release --device 0 --include-ignored --filter probe_counters
//! ```

use tt_device::{Device, Transport, Window};
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::perf::{self, niu, Bank};
use tt_isa::tensix::timestamper::WALL_CLOCK_L;

/// One tile's counters, through the allow-lists.
struct Tile<'a, T: Transport> {
    dev: &'a mut Device<T>,
    window: &'a Window,
    at: NocCoord<Noc0>,
}

impl<T: Transport> Tile<'_, T> {
    fn read(&mut self, addr: u64) -> u32 {
        assert!(perf::may_read(addr), "{addr:#x} is not a counter");
        self.dev.read32(self.window, self.at, addr).unwrap()
    }
}

/// Every register the allow-list lets a profile read, named.
fn readable() -> Vec<(String, u64)> {
    let mut all = vec![
        ("wall clock".to_string(), WALL_CLOCK_L),
        ("feature disable".to_string(), perf::FEATURE_DISABLE),
        ("L1 mux".to_string(), perf::L1_MUX),
    ];
    for bank in Bank::ALL {
        let r = bank.regs();
        for (name, addr) in [
            ("period", r.period),
            ("mode", r.mode),
            ("control", r.control),
            ("cycles", r.cycles),
            ("count", r.count),
        ] {
            all.push((format!("{bank:?} {name}"), addr));
        }
    }
    for noc in 0..2 {
        for index in (0..64).filter(|&i| niu::named(i)) {
            all.push((
                format!("NoC {noc} counter {index}"),
                niu::counter(noc, index),
            ));
        }
    }
    all
}

#[cfg(not(feature = "silicon"))]
mod simulator {
    use super::*;
    use tt_device::tlb::WindowKind;
    use tt_ttsim::{fork_scope, Simulator};

    /// The simulator has the wall clock, the feature bits and, of the NoC counters, the write
    /// acknowledgements, the read responses and the requests outstanding. Every register of the five
    /// banks and the counts of requests and words it refuses, by ending the process: only a card can
    /// check those.
    #[test]
    fn which_registers_the_simulator_has() {
        let mut has = vec![WALL_CLOCK_L, perf::FEATURE_DISABLE];
        for noc in 0..2 {
            let outstanding = niu::OUTSTANDING..niu::OUTSTANDING + 16;
            let indices = [niu::WRITE_ACKS, niu::READ_RESPONSES]
                .into_iter()
                .chain(outstanding);
            has.extend(indices.map(|index| niu::counter(noc, index)));
        }
        for (name, addr) in readable() {
            let answered = fork_scope(|| {
                let mut sim = Simulator::open().unwrap();
                let mut dev = Device::open(sim.transport()).unwrap();
                let window = dev.alloc_window(WindowKind::TwoMib).unwrap();
                let at = tt_tests::harness::tensix_tile();
                Tile {
                    dev: &mut dev,
                    window: &window,
                    at,
                }
                .read(addr);
            })
            .is_ok();
            assert_eq!(answered, has.contains(&addr), "{name} {addr:#x}");
        }
    }
}

#[cfg(feature = "silicon")]
mod card {
    use super::*;
    use tt_device::tlb::WindowKind;
    use tt_isa::l1;
    use tt_isa::perf::Counter;
    use tt_tests::harness::{self, assert_on_silicon};

    impl<T: Transport> Tile<'_, T> {
        fn write(&mut self, addr: u64, value: u32) {
            assert!(
                perf::may_write(addr),
                "{addr:#x} is not a counter's control"
            );
            self.dev.write32(self.window, self.at, addr, value).unwrap();
        }

        /// Act on `control`'s rising edge, and read it back so that the write has landed.
        fn control(&mut self, bank: Bank, action: u32) {
            let control = bank.regs().control;
            self.write(control, 0);
            self.write(control, action);
            assert_eq!(self.read(control), action, "{bank:?}'s control");
        }

        fn start(&mut self, bank: Bank) {
            self.write(bank.regs().period, perf::PERIOD_MAX);
            self.write(bank.regs().mode, 0);
            self.control(bank, perf::START);
        }

        /// Show `counter` at its bank's `count`; the bank must be stopped.
        fn select(&mut self, counter: Counter) -> u32 {
            let r = counter.bank.regs();
            self.write(r.mode, counter.mode_word());
            let shown = (0..100).any(|_| self.read(r.mode) == counter.mode_word());
            assert!(shown, "{counter:?} was never selected");
            self.read(r.count)
        }
    }

    fn on_one_tile(f: impl FnOnce(&mut Tile<'_, tt_kmd::Kmd>)) {
        assert_on_silicon();
        // Not the harness's own opening, which sets the gates' tile up: this writes nothing.
        let kmd = tt_kmd::Kmd::open(tt_tests::backend::device_index()).unwrap();
        let mut dev = Device::open(kmd).unwrap();
        let grid = harness::tensix_grid(&mut dev);
        let x = grid.columns().next().expect("a Tensix column");
        let y = tt_isa::noc::grid::TENSIX_ROWS.start() + 1;
        let window = dev.alloc_window(WindowKind::TwoMib).unwrap();
        println!("MEASURE tile = ({x}, {y})");
        f(&mut Tile {
            dev: &mut dev,
            window: &window,
            at: NocCoord::new(x, y).unwrap(),
        });
    }

    /// Nothing is written. The wall clock runs, no register reads as a dead link's ones, and reading
    /// 4 KiB of the tile's L1 adds at least those 64 words to what it served on NoC 0.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn a_they_can_be_read() {
        on_one_tile(|t| {
            let began = t.read(WALL_CLOCK_L);
            for (name, addr) in readable() {
                let v = t.read(addr);
                println!("MEASURE {name} {addr:#x} = {v:#x}");
                // The period may hold all ones: tt-metal leaves it so.
                assert!(v != u32::MAX || name.ends_with("period"), "{name}: {v:#x}");
            }
            assert_ne!(t.read(WALL_CLOCK_L), began, "the tile's clock stands still");
            let served = niu::counter(0, niu::SERVED_WORDS);
            let before = t.read(served);
            let mut bytes = [0u8; 4096];
            t.dev
                .read(t.window, t.at, l1::TRACE_ARENA.base, &mut bytes)
                .unwrap();
            let words = t.read(served).wrapping_sub(before);
            println!("MEASURE words served for 4096 bytes = {words}");
            assert!((64..=4096).contains(&words), "{words} words");
        });
    }

    /// Each bank counts the cycles between its start and its stop: as many as the wall clock does, read
    /// just outside and just inside of the two. Stopped, it stands still.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn b_a_bank_arms_and_stops() {
        on_one_tile(|t| {
            for bank in Bank::ALL {
                let outer = t.read(WALL_CLOCK_L);
                t.start(bank);
                let inner = t.read(WALL_CLOCK_L);
                std::thread::sleep(std::time::Duration::from_millis(1));
                let inner = t.read(WALL_CLOCK_L).wrapping_sub(inner);
                t.control(bank, perf::STOP);
                let outer = t.read(WALL_CLOCK_L).wrapping_sub(outer);
                let cycles = t.read(bank.regs().cycles);
                let again = t.read(bank.regs().cycles);
                println!("MEASURE {bank:?}: {inner} <= {cycles} <= {outer} cycles");
                assert!((inner..=outer).contains(&cycles), "{bank:?}");
                assert_eq!(cycles, again, "{bank:?} still counts");
            }
        });
    }

    /// With the banks stopped, every select shows itself and leaves the window's cycles as they are. No
    /// count passes its cycles, and the matrix unit, which nothing drives, did nothing.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn c_a_select_shows_its_counter() {
        on_one_tile(|t| {
            for bank in Bank::ALL {
                t.start(bank);
            }
            for bank in Bank::ALL {
                t.control(bank, perf::STOP);
            }
            let stalls = Counter::STALLED;
            for c in [
                Counter::FPU,
                Counter::SFPU,
                Counter::MATH,
                Counter::SOURCE_READY,
                Counter::MATH_STARTED,
                Counter::MATH_AVAILABLE,
                Counter::UNPACK_A,
                Counter::UNPACK_B,
                Counter::PACKER,
                stalls[0],
                stalls[1],
                stalls[2],
                Counter::WAIT_SRC_A,
                Counter::WAIT_SRC_B,
                Counter::WAIT_SEMAPHORE_MATH,
                Counter::WAIT_SEMAPHORE_PACK,
                Counter::L1_UNPACK_A,
                Counter::L1_UNPACK_A.granted(),
            ] {
                let cycles = t.read(c.bank.regs().cycles);
                let count = t.select(c);
                println!("MEASURE {c:?} = {count} of {cycles} cycles");
                assert_eq!(
                    t.read(c.bank.regs().cycles),
                    cycles,
                    "{c:?} moved the window"
                );
                assert!(count <= cycles, "{c:?}");
                if c.bank == Bank::Math {
                    assert_eq!(count, 0, "{c:?}: nothing drives it");
                }
            }
        });
    }

    /// Whether a bank's cycles can be read while it counts, which no source says. Either answer passes;
    /// the stop after it must still give the window's cycles.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn d_is_a_running_bank_live() {
        on_one_tile(|t| {
            for bank in Bank::ALL {
                t.start(bank);
                let clock = t.read(WALL_CLOCK_L);
                let seen = [(); 3].map(|()| t.read(bank.regs().cycles));
                let least = t.read(WALL_CLOCK_L).wrapping_sub(clock);
                t.control(bank, perf::STOP);
                let cycles = t.read(bank.regs().cycles);
                let live = seen[0] < seen[1] && seen[1] < seen[2] && seen[2] <= cycles;
                println!("MEASURE {bank:?} running: {seen:?}, stopped {cycles}: live {live}");
                assert!(
                    cycles >= least,
                    "{bank:?}: {cycles} of at least {least} cycles"
                );
            }
        });
    }
}
