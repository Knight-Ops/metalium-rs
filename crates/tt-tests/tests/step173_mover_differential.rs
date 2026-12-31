//! Differential gate for B's reads: a list of reads lands exactly what a host `memcpy` from a
//! mirror of the DRAM says. (Until 2026-11-28 it also ran host-encoded reads, the deleted
//! `fast-reads` mode.)
//!
//! This holds the property that matters to everything above the mover: the bytes in L1 are the
//! bytes of the oracle. Seeded random lists of reads of mixed sizes (one request, and several), on
//! every channel and port, with `WAIT`s between, into disjoint destinations; the window is poisoned
//! before every list and compared whole afterwards.
//!
//! **Negative control:** a read whose destination is moved by 64 bytes is another valid read:
//! nothing on the host or the card can call it wrong, because only the oracle knows where it was
//! meant to land. It lands the bytes 64 late, and the comparison used above must report that as a
//! mismatch, or it would not catch a mover that reads or writes the wrong place.
//!
//! `cargo test -p tt-tests --test step173_mover_differential`; on silicon through `cargo xtask
//! silicon`.

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::{op, Mover};
use tt_isa::dram::PORTS;
use tt_isa::noc::Noc0;
use tt_kernels::dm::DataMover;
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev};

const L1_AT: u32 = 0x2_0000;
/// The destination window in L1: 192 KiB, the slots of one list.
const WINDOW: usize = 192 << 10;
const POISON: u8 = 0xA5;
/// Where the source data lies in every channel, and how much of each is used.
const DRAM_AT: u64 = (300 << 20) + 0x100_0000;
const REGION: usize = 512 << 10;
const CHANNELS: usize = 8;
/// Request sizes: one request each up to 16 KiB, then two and a bit.
const LENS: [u32; 9] = [
    64,
    1024,
    2048,
    4096,
    4160,
    8192,
    16384,
    16384 + 64,
    16384 + 4096,
];
const LISTS: u64 = 24;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    (0..len).map(|_| r.next() as u8).collect()
}

fn start(d: &mut Dev<'_>, w: &Window) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).unwrap();
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    DataMover::start_on(d, w, t, &dram, Mover::B, tt_firmware_images::DM_B.1).unwrap()
}

/// The DRAM the lists read, channel by channel, written to the card and kept as the oracle's mirror.
fn fill_dram(d: &mut Dev<'_>, w: &Window, w4: &Window) -> Vec<Vec<u8>> {
    let dram = d.dram_grid(w).unwrap();
    let mirror: Vec<Vec<u8>> = (0..CHANNELS)
        .map(|c| pattern(REGION, 0xD1FF + c as u64))
        .collect();
    for (c, ch) in dram.channels().enumerate() {
        d.dram_write(w4, ch.range(DRAM_AT, REGION as u64).unwrap(), &mirror[c])
            .unwrap();
    }
    mirror
}

/// A random list and the L1 window it must leave: reads of mixed sizes into disjoint slots,
/// `WAIT`s between some of them.
fn random_list(r: &mut Rng, mirror: &[Vec<u8>]) -> (Vec<[u32; 8]>, Vec<u8>) {
    let mut list = Vec::new();
    let mut want = vec![POISON; WINDOW];
    let mut at = 0usize;
    while list.len() < 24 {
        if r.below(100) < 15 {
            list.push([op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
            continue;
        }
        let len = LENS[r.below(LENS.len() as u64) as usize] as usize;
        if at + len > WINDOW {
            break;
        }
        let (c, port) = (r.below(CHANNELS as u64) as usize, r.below(u64::from(PORTS)));
        let off = 64 * r.below(((REGION - len) / 64 + 1) as u64) as usize;
        list.push([
            op::READ,
            c as u32,
            port as u32,
            (DRAM_AT + off as u64) as u32,
            L1_AT + at as u32,
            len as u32,
            0,
            0,
        ]);
        want[at..at + len].copy_from_slice(&mirror[c][off..off + len]);
        at += len.next_multiple_of(64);
    }
    (list, want)
}

/// The first byte at which `got` and `want` differ.
fn first_difference(got: &[u8], want: &[u8]) -> Option<usize> {
    got.iter().zip(want).position(|(a, b)| a != b)
}

/// Run `list` on `m` from a poisoned window and return the window.
fn run(d: &mut Dev<'_>, w: &Window, m: &mut DataMover<Noc0>, list: &[[u32; 8]]) -> Vec<u8> {
    let t = m.tile();
    d.l1_write(w, t, u64::from(L1_AT), &vec![POISON; WINDOW])
        .unwrap();
    m.run_list(d, w, list).unwrap();
    let mut back = vec![0u8; WINDOW];
    d.l1_read(w, t, u64::from(L1_AT), &mut back).unwrap();
    back
}

#[test]
fn every_way_a_read_travels_lands_the_oracles_bytes() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let mirror = fill_dram(d, &w, &w4);
        let mut m = start(d, &w);
        let mut reads = 0;
        let mut r = Rng(0x173);
        for i in 0..LISTS {
            let (list, want) = random_list(&mut r, &mirror);
            let got = run(d, &w, &mut m, &list);
            assert!(
                first_difference(&got, &want).is_none(),
                "list {i}: first difference at byte {:?}",
                first_difference(&got, &want)
            );
            reads += list.iter().filter(|e| e[0] == op::READ).count();
        }
        assert!(reads > 200, "{reads} reads");
        m.stop(d, &w).unwrap();
    });
}

/// The comparison has teeth: see the module docs.
#[test]
fn a_consistent_but_wrong_entry_is_a_mismatch() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let mirror = fill_dram(d, &w, &w4);
        let mut m = start(d, &w);
        let t = m.tile();
        let plain = [op::READ, 3, 0, DRAM_AT as u32 + 0x1000, L1_AT, 4096, 0, 0];
        let want = {
            let mut v = vec![POISON; WINDOW];
            v[..4096].copy_from_slice(&mirror[3][0x1000..0x2000]);
            v
        };
        // The control: the entry as meant lands the oracle's bytes.
        assert!(first_difference(&run(d, &w, &mut m, &[plain]), &want).is_none());
        // The same, destination moved by 64 bytes. It is another valid read (an aligned
        // destination inside L1), so the host's check passes it and the card runs it: only the
        // oracle knows where it was meant to land.
        let mut wrong = plain;
        wrong[4] += 64;
        d.l1_write(&w, t, u64::from(L1_AT), &vec![POISON; WINDOW])
            .unwrap();
        let n = m.enqueue(d, &w, &[wrong]).unwrap();
        m.wait_for(d, &w, n).unwrap();
        let mut back = vec![0u8; WINDOW];
        d.l1_read(&w, t, u64::from(L1_AT), &mut back).unwrap();
        assert!(
            first_difference(&back, &want).is_some(),
            "a read 64 bytes late compared equal to the oracle"
        );
        assert_eq!(
            &back[64..64 + 4096],
            &want[..4096],
            "it landed whole, 64 late"
        );
        m.stop(d, &w).unwrap();
    });
}

/// RISCV B's own read issue (`noc::issue_dram_read`, the mover's) and `noc::issue_dram_on` (NC's and the
/// probe images') must send the same request for the same read: one body writes both, and this holds
/// them to it. The same read goes through the mover as a list's plain `READ`, then through `read_loop_b`,
/// which sends the host's own encoding of it (`tt_tests::read_loop::request`) by `issue_dram_on`; after
/// each, the host reads the ten registers of request initiator 0 that a read writes. Simulator only: no host read of a tile's
/// NoC interface registers has been tried on a card, and none is needed there.
#[cfg(not(feature = "silicon"))]
#[test]
fn the_movers_read_sets_the_initiator_as_issue_dram_on_does() {
    use tt_isa::noc::niu::initiator::*;
    use tt_tests::read_loop::{go, hold, load, request, wait, Run};
    const NIU0: u64 = 0xFFB2_0000;
    // Not `BRCST_EXCLUDE`, which neither writes and the simulator refuses to read (ttsim-divergence.md).
    const REGISTERS: [u64; 10] = [
        TARG_ADDR_LO,
        TARG_ADDR_MID,
        TARG_ADDR_HI,
        RET_ADDR_LO,
        RET_ADDR_MID,
        RET_ADDR_HI,
        PACKET_TAG,
        CTRL,
        AT_LEN_BE,
        AT_DATA,
    ];
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        fill_dram(d, &w, &w4);
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let registers = |d: &mut Dev<'_>| REGISTERS.map(|r| d.read32(&w, t, NIU0 + r).unwrap());
        // Channel, port, offset into the region, offset into the window, bytes: one request each, odd but
        // congruent addresses among them.
        let mut seen = Vec::new();
        for (c, port, off, at, len) in [
            (3u8, 0u8, 0x1000u64, 0u32, 4096u32),
            (5, 2, 0x2041, 0x41, 2112),
            (0, 1, 0x40, 0x1_0000, 64),
            (7, 0, 0, 0x8000, 16384),
            (2, 1, 0x123, 0x23, 63),
        ] {
            let mut m = start(d, &w);
            let entry = [
                op::READ,
                u32::from(c),
                u32::from(port),
                (DRAM_AT + off) as u32,
                L1_AT + at,
                len,
                0,
                0,
            ];
            run(d, &w, &mut m, &[entry]);
            let movers = registers(d);
            m.stop(d, &w).unwrap();
            let r = request(&dram, t, c, port, DRAM_AT + off, L1_AT + at, len);
            let window = L1_AT..L1_AT + WINDOW as u32;
            load(
                d,
                &w,
                t,
                &Run {
                    requests: &[r],
                    window,
                    passes: 1,
                    reps: 1,
                    cap: 0,
                },
            );
            go(d, &w, t, 1);
            wait(d, &w, t, 1).unwrap();
            let probes = registers(d);
            hold(d, &w, t);
            assert_eq!(movers, probes, "channel {c} port {port} {off:#x} {len}");
            // The registers are the read's, not something either left behind.
            assert_eq!((movers[0], movers[3], movers[8]), (r.targ, r.ret, r.len));
            seen.push(movers);
        }
        seen.dedup();
        assert_eq!(seen.len(), 5, "two reads left the same registers");
    });
}
