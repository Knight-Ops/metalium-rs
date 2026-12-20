//! The first use of a tile's hardware counters ([`tt_isa::perf`]), by a core of the tile.
//!
//! RISCV B carries out a list of accesses (`tt-firmware/src/bin/counter_probe_b.rs`) and the host reads
//! nothing but L1: a load that is never answered then stops B, and the list's progress names it. After a missed
//! deadline the host touches no register of the tile, its soft reset included, which is in the same block and
//! could wait behind that load. **The card must be reset before anything else uses it.**
//!
//! On the simulator: the list is carried out in order, ends early where it should, and a forbidden address
//! is refused before the first access. It has none of the five banks, so it checks no store.
//!
//! On a card, five tests to run in this order, each only once the one before has passed: read, arm and
//! stop, read one bank after another, select, read while counting. They are ignored, so that nothing but a deliberate run touches these
//! registers:
//!
//! ```text
//! cargo xtask silicon --release --profile --device 0 --include-ignored --filter probe_counters
//! ```
//!
//! What the end of a card test means:
//!
//! - **Passed:** a core of the tile made every access named in its output, each was answered, and the values
//!   fit the test's own check. Says nothing of a register the test does not name.
//! - **"never returned":** B made the access named and got no answer. Nothing but L1 was read since. The tile is
//!   stuck: reset the card, run no later test, and leave that register alone.
//! - **"ended at access"** or a failed check: every access was answered, but a value is odd: all ones, a word
//!   that does not read back as written, a count past its window. The tile is not stuck. The register does
//!   not mean what we took it to mean, so no later test runs before that is explained.
//! - **"refused access":** the address is not on the list of allowed ones. Nothing was touched.
//!
//! No test writes the register that chooses which ports the L1 counters watch ([`perf::L1_MUX`]): it is only
//! read, and the counts are those of the choice a reset leaves.

// The image is built only with the `profile` feature.
#![cfg(feature = "profile")]

use tt_device::{Device, Transport, Window};
use tt_isa::mailbox::{self, status};
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::perf::{self, niu, probe, Bank};
use tt_isa::tensix::timestamper::WALL_CLOCK_L;

/// Simulated cycles a list may take. On a card the same number is nanoseconds, raised to the device
/// layer's one-second floor; the longest list waits about 4 ms.
const BUDGET: u64 = 2_000_000;

/// The accesses of one run, named.
#[derive(Default)]
struct List(Vec<(String, [u32; 3])>);

impl List {
    /// Returns where its result will be.
    fn push(&mut self, name: impl Into<String>, kind: u32, addr: u64, value: u32) -> usize {
        self.0.push((name.into(), [kind, addr as u32, value]));
        self.0.len() - 1
    }

    fn read(&mut self, name: impl Into<String>, addr: u64) -> usize {
        self.push(name, probe::READ, addr, 0)
    }

    fn clock(&mut self) -> usize {
        self.read("wall clock", WALL_CLOCK_L)
    }

    /// What ran, with the results that returned.
    fn told(&self, got: &[u32]) -> String {
        let mut out = String::new();
        for (k, (name, [kind, addr, value])) in self.0.iter().enumerate() {
            let what = match *kind {
                probe::WRITE => format!("write {value:#x} to"),
                probe::WAIT => format!("wait {value} cycles"),
                probe::UNTIL => format!("read until {value:#x}"),
                _ => "read".to_string(),
            };
            let result = got
                .get(k)
                .map_or("never made".into(), |v| format!("{v:#x}"));
            out += &format!("MEASURE {k}: {what} {name} {addr:#x} = {result}\n");
        }
        out
    }
}

/// Run `list` on B. A list that was cut short, refused or never finished is an error that names the access.
fn run<T: Transport>(
    dev: &mut Device<T>,
    w: &Window,
    tile: NocCoord<Noc0>,
    list: &List,
) -> Result<Vec<u32>, String> {
    let n = list.0.len() as u32;
    assert!(n <= probe::MAX, "{n} accesses");
    let word = |v: u32| v.to_le_bytes();
    let header: Vec<u8> = [n, 0, 0, 0].into_iter().flat_map(word).collect();
    dev.write(w, tile, probe::COUNT, &header).unwrap();
    for (k, (_, [kind, addr, value])) in list.0.iter().enumerate() {
        let access: Vec<u8> = [*kind, *addr, *value, 0]
            .into_iter()
            .flat_map(word)
            .collect();
        dev.write(w, tile, probe::access(k as u32), &access)
            .unwrap();
    }
    dev.write32(w, tile, mailbox::STATUS, 0).unwrap();
    let (core, image, at) = tt_firmware_images::COUNTER_PROBE_B;
    dev.load_and_start(w, tile, core, image, at).unwrap();
    let ended = dev
        .wait_for_status(w, tile, BUDGET, |s| s == status::DONE)
        .unwrap();
    let mut l1 = |at| dev.read32(w, tile, at).unwrap();
    let [started, returned, refused] =
        [probe::STARTED, probe::RETURNED, probe::REFUSED].map(&mut l1);
    let got: Vec<u32> = (0..returned.min(n)).map(|k| l1(probe::result(k))).collect();
    let name = |k: u32| &list.0[(k.clamp(1, n) - 1) as usize];
    if refused != 0 {
        return Err(format!("refused access {refused}, {:x?}", name(refused)));
    }
    if let Err(e) = ended {
        // Nothing but L1 from here on: no reset of the core.
        return Err(format!(
            "{}access {started}, {:x?}, never returned ({returned} did): {e}. Reset the card before \
             anything else uses it.",
            list.told(&got),
            name(started)
        ));
    }
    if returned < n {
        return Err(format!(
            "{}ended at access {returned}, {:x?}",
            list.told(&got),
            name(returned)
        ));
    }
    Ok(got)
}

/// Every register the allow-list lets a profile read, the best vouched for first: what our own gates
/// read on a card, the NoC counters the ISA documentation lists, then what only tt-metal names.
fn readable() -> Vec<(String, u64)> {
    let mut all = vec![
        ("wall clock".to_string(), WALL_CLOCK_L),
        ("feature disable".to_string(), perf::FEATURE_DISABLE),
    ];
    for noc in 0..2 {
        for index in (0..64).filter(|&i| niu::named(i)) {
            all.push((
                format!("NoC {noc} counter {index}"),
                niu::counter(noc, index),
            ));
        }
    }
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
    all.push(("L1 mux".to_string(), perf::L1_MUX));
    all
}

#[cfg(not(feature = "silicon"))]
mod simulator {
    use super::*;
    use tt_device::tlb::WindowKind;
    use tt_isa::tensix::SOFT_RESET_0;
    use tt_ttsim::{fork_scope, Simulator};

    /// `f` in a child of its own; `false` if the simulator ended the process.
    fn child(
        f: impl FnOnce(&mut dyn FnMut(&List) -> (Result<Vec<u32>, String>, [u32; 3])),
    ) -> bool {
        fork_scope(|| {
            let mut sim = Simulator::open().unwrap();
            let mut dev = Device::open(sim.transport()).unwrap();
            let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
            let tile = tt_tests::harness::tensix_tile();
            f(&mut |list| {
                let r = run(&mut dev, &w, tile, list);
                let progress = [probe::STARTED, probe::RETURNED, probe::REFUSED]
                    .map(|at| dev.read32(&w, tile, at).unwrap());
                (r, progress)
            });
        })
        .is_ok()
    }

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
            let answered = child(|run| {
                let mut list = List::default();
                list.read(name.clone(), addr);
                run(&list).0.unwrap();
            });
            assert_eq!(answered, has.contains(&addr), "{name} {addr:#x}");
        }
    }

    /// Every access is made, in order: the clock only rises, and a wait lasts as long as it was told to.
    #[test]
    fn a_list_is_carried_out_in_order() {
        assert!(child(|run| {
            let mut list = List::default();
            let first = list.clock();
            let wait = list.push("wall clock", probe::WAIT, WALL_CLOCK_L, 5000);
            let second = list.clock();
            let bits = list.read("feature disable", perf::FEATURE_DISABLE);
            let third = list.clock();
            let (got, progress) = run(&list);
            let got = got.unwrap();
            assert_eq!(progress, [5, 5, 0]);
            assert!(got[wait] >= 5000);
            assert!(got[second].wrapping_sub(got[first]) >= got[wait]);
            assert_ne!(got[third], got[second]);
            assert_ne!(got[bits], u32::MAX);
        }));
    }

    /// A value that never shows ends the run there, and the access after it is not made.
    #[test]
    fn a_list_ends_at_the_first_oddity() {
        assert!(child(|run| {
            let mut list = List::default();
            list.clock();
            list.push(
                "feature disable",
                probe::UNTIL,
                perf::FEATURE_DISABLE,
                0xDEAD_BEEF,
            );
            list.clock();
            let (got, progress) = run(&list);
            assert!(got.unwrap_err().contains("ended at access 2"));
            assert_eq!(progress, [2, 2, 0]);
        }));
    }

    /// An address off the lists is refused wherever it stands, before the first access is made: to read, and
    /// to write a word that may only be read.
    #[test]
    fn a_forbidden_access_stops_the_list_before_it_begins() {
        assert!(child(|run| {
            for (kind, addr) in [
                (probe::READ, SOFT_RESET_0),
                (probe::WRITE, SOFT_RESET_0),
                (probe::WRITE, perf::FEATURE_DISABLE),
                (99, WALL_CLOCK_L),
            ] {
                let mut list = List::default();
                list.clock();
                list.push("forbidden", kind, addr, 0);
                let (got, progress) = run(&list);
                assert!(got.unwrap_err().contains("refused access 2"), "{addr:#x}");
                assert_eq!(progress, [0, 0, 2], "{addr:#x}");
            }
        }));
    }
}

#[cfg(feature = "silicon")]
mod card {
    use super::*;
    use tt_device::tlb::WindowKind;
    use tt_isa::l1;
    use tt_isa::perf::Counter;
    use tt_tests::harness::{self, assert_on_silicon};

    /// The bank starts or stops on the rising edge of `action`, and the word is read back.
    fn control(list: &mut List, bank: Bank, action: u32) {
        let at = bank.regs().control;
        list.push(format!("{bank:?} control"), probe::WRITE, at, 0);
        list.push(format!("{bank:?} control"), probe::WRITE, at, action);
        list.push(format!("{bank:?} control"), probe::UNTIL, at, action);
    }

    fn start(list: &mut List, bank: Bank) {
        let r = bank.regs();
        list.push(
            format!("{bank:?} period"),
            probe::WRITE,
            r.period,
            perf::PERIOD_MAX,
        );
        list.push(format!("{bank:?} mode"), probe::WRITE, r.mode, 0);
        control(list, bank, perf::START);
    }

    fn cycles(list: &mut List, bank: Bank) -> usize {
        list.read(format!("{bank:?} cycles"), bank.regs().cycles)
    }

    fn mode(list: &mut List, bank: Bank, word: u32) {
        let at = bank.regs().mode;
        list.push(format!("{bank:?} mode"), probe::WRITE, at, word);
        list.push(format!("{bank:?} mode"), probe::UNTIL, at, word);
    }

    /// The bank's cycles, read so that they are its own whatever was read before: its mode written and read
    /// back, then the cycles twice, of which the second counts. A stopped bank's first read has given the
    /// cycles of the bank read before it (run 1797796893). Which of the two steps it takes is
    /// [`bb_whose_cycles_a_first_read_gives`]'s to say.
    fn settled(list: &mut List, bank: Bank) -> usize {
        mode(list, bank, 0);
        cycles(list, bank);
        cycles(list, bank)
    }

    /// Run `list` on one tile, print every access with its result, and hand over the results. The
    /// device is closed without another look at the tile if an access never returned.
    fn on_one_tile(
        list: &List,
        then: impl FnOnce(&mut Device<tt_kmd::Kmd>, &Window, NocCoord<Noc0>, &[u32]),
    ) {
        assert_on_silicon();
        // Not the harness's own opening, which sets the gates' tile up.
        let kmd = tt_kmd::Kmd::open(tt_tests::backend::device_index()).unwrap();
        let mut dev = Device::open(kmd).unwrap();
        let grid = harness::tensix_grid(&mut dev);
        let x = grid.columns().next().expect("a Tensix column");
        let y = tt_isa::noc::grid::TENSIX_ROWS.start() + 1;
        let tile = NocCoord::new(x, y).unwrap();
        let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
        println!("MEASURE tile = ({x}, {y})");
        let got = run(&mut dev, &w, tile, list).unwrap_or_else(|e| panic!("{e}"));
        print!("{}", list.told(&got));
        then(&mut dev, &w, tile, &got);
    }

    /// Nothing is written. The wall clock runs, no register reads all ones, and 4 KiB that the host reads
    /// from the tile's L1 adds at least those 64 words to what it served on NoC 0.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn a_they_can_be_read() {
        let mut list = List::default();
        let began = list.clock();
        for (name, addr) in readable() {
            // The period may hold all ones: tt-metal leaves it so.
            let kind = if name.ends_with("period") {
                probe::READ_ANY
            } else {
                probe::READ
            };
            list.push(name, kind, addr, 0);
        }
        let ended = list.clock();
        let mut served = List::default();
        served.read("words served", niu::counter(0, niu::SERVED_WORDS));
        on_one_tile(&list, |dev, w, tile, got| {
            assert_ne!(got[began], got[ended], "the tile's clock stands still");
            let before = run(dev, w, tile, &served).unwrap()[0];
            let mut bytes = [0u8; 4096];
            dev.read(w, tile, l1::TRACE_ARENA.base, &mut bytes).unwrap();
            let words = run(dev, w, tile, &served).unwrap()[0].wrapping_sub(before);
            println!("MEASURE words served for 4096 bytes and the host's polling = {words}");
            assert!((64..=8192).contains(&words), "{words} words");
        });
    }

    /// Each bank counts the cycles between its start and its stop: as many as the wall clock does, read
    /// just outside and just inside of the two. Stopped, it stands still.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn b_a_bank_arms_and_stops() {
        let mut list = List::default();
        let at = Bank::ALL.map(|bank| {
            let outer = list.clock();
            start(&mut list, bank);
            let inner = list.clock();
            list.push("wall clock", probe::WAIT, WALL_CLOCK_L, 1_000_000);
            let inner_end = list.clock();
            control(&mut list, bank, perf::STOP);
            let outer_end = list.clock();
            let cycles = list.read(format!("{bank:?} cycles"), bank.regs().cycles);
            let again = list.read(format!("{bank:?} cycles"), bank.regs().cycles);
            (bank, [outer, inner, inner_end, outer_end, cycles, again])
        });
        on_one_tile(&list, |_, _, _, got| {
            for (bank, at) in at {
                let [outer, inner, inner_end, outer_end, cycles, again] = at.map(|i| got[i]);
                let least = inner_end.wrapping_sub(inner);
                let most = outer_end.wrapping_sub(outer);
                println!("MEASURE {bank:?}: {least} <= {cycles} <= {most} cycles");
                assert!((least..=most).contains(&cycles), "{bank:?}");
                assert_eq!(cycles, again, "{bank:?} still counts");
            }
        });
    }

    /// Five stopped windows of clearly different length. For every ordered pair of banks the one is read,
    /// then the other, each twice: first with nothing between, before any mode is written after the stop,
    /// then with the other's mode written and read back between. A stale value is then another bank's
    /// window, and names it. Prints every read that was wrong. Fails if a value is no bank's window, or if a
    /// second read behind a mode write is wrong: then [`settled`] settles nothing.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn bb_whose_cycles_a_first_read_gives() {
        let mut list = List::default();
        let began = Bank::ALL.map(|bank| {
            let at = list.clock();
            start(&mut list, bank);
            at
        });
        let ended = Bank::ALL.map(|bank| {
            list.push("wall clock", probe::WAIT, WALL_CLOCK_L, 5000);
            control(&mut list, bank, perf::STOP);
            list.clock()
        });
        let banks = Bank::ALL.len();
        // Whether a mode was written between, which read of the bank it was, the bank, the access.
        let mut reads = Vec::new();
        for written in [false, true] {
            for one in 0..banks {
                for other in (0..banks).filter(|&other| other != one) {
                    for k in [one, other] {
                        if written && k == other {
                            mode(&mut list, Bank::ALL[k], 0);
                        }
                        for nth in 0..2 {
                            // `one` is read behind no mode write of its own in either half.
                            let behind = written && k == other;
                            reads.push((behind, nth, k, cycles(&mut list, Bank::ALL[k])));
                        }
                    }
                }
            }
        }
        on_one_tile(&list, |_, _, _, got| {
            // A bank's window is its last read behind a mode write, and fits the clocks around it: its
            // own five accesses and two clock reads apart (340 cycles in run 1797796892).
            let window: Vec<u32> = (0..banks)
                .map(|k| {
                    let last = reads.iter().rev().find(|r| r.0 && r.2 == k).unwrap();
                    let most = got[ended[k]].wrapping_sub(got[began[k]]);
                    let cycles = got[last.3];
                    println!("MEASURE {:?}: {cycles} of at most {most}", Bank::ALL[k]);
                    assert!(cycles <= most && most - cycles < 1000, "{cycles} of {most}");
                    cycles
                })
                .collect();
            for (k, a) in window.iter().enumerate() {
                let apart = window[..k].iter().all(|b| a.abs_diff(*b) > 2500);
                assert!(apart, "two windows are alike: {window:?}");
            }
            let mut wrong = [[0; 2]; 2];
            let mut all = [[0; 2]; 2];
            for &(behind, nth, bank, at) in &reads {
                let of = window.iter().position(|&w| w == got[at]);
                let of = of.unwrap_or_else(|| panic!("access {at} is no bank's window"));
                all[usize::from(behind)][nth] += 1;
                if of != bank {
                    wrong[usize::from(behind)][nth] += 1;
                    let (bank, of) = (Bank::ALL[bank], Bank::ALL[of]);
                    println!(
                        "MEASURE access {at}: read {} of {bank:?} gave {of:?}'s",
                        nth + 1
                    );
                }
            }
            for (behind, what) in ["no mode written", "behind a mode write"]
                .iter()
                .enumerate()
            {
                for nth in 0..2 {
                    let (n, of) = (wrong[behind][nth], all[behind][nth]);
                    println!("MEASURE {what}, read {}: {n} of {of} wrong", nth + 1);
                }
            }
            assert_eq!(wrong[1][1], 0, "a second read behind a mode write is stale");
        });
    }

    /// With the banks stopped, every select shows itself and leaves the window's cycles as they are. No
    /// count passes its cycles, and the matrix unit, which nothing drives, did nothing.
    #[test]
    #[ignore = "first use of these registers: run deliberately, in order"]
    fn c_a_select_shows_its_counter() {
        let stalls = Counter::STALLED;
        let mut list = List::default();
        for bank in Bank::ALL {
            start(&mut list, bank);
        }
        for bank in Bank::ALL {
            control(&mut list, bank, perf::STOP);
        }
        let at = [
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
        ]
        .map(|c| {
            let r = c.bank.regs();
            let before = settled(&mut list, c.bank);
            list.push(format!("{c:?}"), probe::WRITE, r.mode, c.mode_word());
            list.push(format!("{c:?}"), probe::UNTIL, r.mode, c.mode_word());
            let count = list.read(format!("{c:?}"), r.count);
            let after = list.read(format!("{:?} cycles", c.bank), r.cycles);
            (c, [before, count, after])
        });
        on_one_tile(&list, |_, _, _, got| {
            for (c, at) in at {
                let [before, count, after] = at.map(|i| got[i]);
                assert_eq!(before, after, "{c:?} moved the window");
                assert!(count <= after, "{c:?}: {count} of {after}");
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
        let mut list = List::default();
        let at = Bank::ALL.map(|bank| {
            start(&mut list, bank);
            let from = list.clock();
            // The first read may still show the bank read before.
            cycles(&mut list, bank);
            let seen = [(); 3].map(|()| cycles(&mut list, bank));
            let to = list.clock();
            control(&mut list, bank, perf::STOP);
            let cycles = settled(&mut list, bank);
            (bank, from, seen, to, cycles)
        });
        on_one_tile(&list, |_, _, _, got| {
            for (bank, from, seen, to, cycles) in at {
                let seen = seen.map(|i| got[i]);
                let least = got[to].wrapping_sub(got[from]);
                let cycles = got[cycles];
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
