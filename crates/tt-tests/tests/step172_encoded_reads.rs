//! The B mover runs every read as a plain entry it decodes and checks itself, and the retired
//! host-encoded read (`op::RETIRED_READ_ENCODED`, 0x4A) is an unknown op everywhere.
//!
//! Until 2026-11-28 the mover could also be built in a "fast" mode (`fast-reads`, with
//! `encoded-guard`) that ran reads the host had encoded and checked on a checksum alone; D2 measured
//! it at most 1.4% faster on the parity workloads and it was deleted
//! (`docs/learnings/failed-approaches.md`). This gate keeps what is left of that contract:
//! - the image reports neither retired capability bit (`dm::caps`), so no host mistakes it for one
//!   that runs encoded reads;
//! - plain reads are uploaded and run as plain reads;
//! - the retired op is refused by the host before any PCIe (`MoverError::OP` on B, `MoverError::DIRECTION` on
//!   NC), and, sent past the host, by the card, which moves nothing and survives. The entry carries
//!   a plain read's operands, so a card that ran it as one would land bytes the poison shows.
//!
//! `cargo test -p tt-tests --test step172_encoded_reads`; on silicon through `cargo xtask silicon`.

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::{self, op, Mover};
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, DmError};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev};

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        })
        .collect()
}

const L1_AT: u32 = 0x2_0000;
const DRAM_AT: u64 = 300 << 20;
const POISON: u8 = 0xA5;
/// Reads per list, each into its own slot.
const READS: u32 = 8;

fn start(d: &mut Dev<'_>, w: &Window, mover: Mover) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).unwrap();
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let image = match mover.core {
        tt_isa::tensix::Core::NC => tt_firmware_images::DM_NC.1,
        _ => tt_firmware_images::DM_B.1,
    };
    DataMover::start_on(d, w, t, &dram, mover, image).unwrap()
}

fn plain(channel: u32, port: u32, offset: u32, l1: u32, len: u32) -> [u32; 8] {
    [op::READ, channel, port, offset, l1, len, 0, 0]
}

/// Where `good`'s source data lies in channel 0.
const GOOD_AT: u64 = DRAM_AT + 0xC0_0000;

/// The retired `READ_ENCODED` op (`op::RETIRED_READ_ENCODED`) with a plain `READ`'s operands: 4 KiB
/// from channel 0 into `L1_AT`. Were it ever run as a read it would be a valid one into this test's
/// own L1 and DRAM, which the poison would show; it names no NoC coordinate of its own.
fn retired() -> [u32; 8] {
    let mut e = plain(0, 0, GOOD_AT as u32, L1_AT, 4096);
    e[0] = op::RETIRED_READ_ENCODED;
    e
}

/// `GOOD_AT`'s 4 KiB of source data, written to channel 0.
fn source(d: &mut Dev<'_>, w: &Window, w4: &Window) -> Vec<u8> {
    let dram = d.dram_grid(w).unwrap();
    let ch = dram.channel(0).unwrap();
    let data = pattern(4096, 99);
    d.dram_write(w4, ch.range(GOOD_AT, 4096).unwrap(), &data)
        .unwrap();
    data
}

#[test]
fn nc_refuses_the_retired_op() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let mut m = start(d, &w, Mover::NC);
        let r = m.run_list(d, &w, &[retired()]);
        assert!(
            matches!(r, Err(DmError::Invalid(dm::MoverError::DIRECTION))),
            "{r:?}"
        );
        m.stop(d, &w).unwrap();
    });
}

/// A list's reads land in the data arena (`tt_isa::l1::DATA`): one aimed at the mover's mailbox, its
/// reserved bytes, its list ring or the image is refused by the host before any PCIe, whatever the
/// read would otherwise be (a valid, aligned, in-range one). The control: the same read into the arena runs.
#[test]
fn a_read_cannot_be_aimed_at_the_movers_own_l1() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let mut m = start(d, &w, Mover::B);
        let data = source(d, &w, &w4);
        let off = GOOD_AT as u32;
        for (what, l1) in [
            ("the reserved bytes", dm::RESERVED_ENDPOINTS as u32),
            ("the mailbox", Mover::B.mailbox as u32),
            ("the list ring", Mover::B.list as u32),
            ("the image", Mover::B.image_base as u32),
            ("past the arena's end", tt_isa::l1::DATA.end as u32 - 64),
        ] {
            // 128 bytes: the last aligned unit of the arena and the one after it.
            let r = m.run_list(d, &w, &[plain(0, 0, off, l1 + off % 64, 128)]);
            assert!(
                matches!(r, Err(DmError::Invalid(dm::MoverError::RANGE))),
                "{what}: {r:?}"
            );
        }
        m.run_list(d, &w, &[plain(0, 0, off, L1_AT, 4096)]).unwrap();
        let mut back = [0u8; 4096];
        d.l1_read(&w, m.tile(), u64::from(L1_AT), &mut back)
            .unwrap();
        assert!(back[..] == data[..], "the control read did not land");
        m.stop(d, &w).unwrap();
    });
}

#[test]
fn plain_reads_are_sent_and_run_as_plain_reads() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let mut m = start(d, &w, Mover::B);
        let t = m.tile();
        let ch = dram.channel(2).unwrap();
        let base = DRAM_AT + 0x40_0000;
        let total = (READS * 4096) as usize;
        let data = pattern(total, 3);
        d.dram_write(&w4, ch.range(base, total as u64).unwrap(), &data)
            .unwrap();
        let list: Vec<[u32; 8]> = (0..READS)
            .map(|i| plain(2, 0, base as u32 + i * 4096, L1_AT + i * 4096, 4096))
            .collect();
        d.l1_write(&w, t, u64::from(L1_AT), &vec![POISON; total])
            .unwrap();
        m.run_list(d, &w, &list).unwrap();
        let mut back = vec![0u8; total];
        d.l1_read(&w, t, u64::from(L1_AT), &mut back).unwrap();
        assert!(back == data);
        for i in 0..u64::from(READS) {
            let first = d
                .read32(&w, t, m.mover().list + i * dm::ENTRY_BYTES)
                .unwrap();
            assert_eq!(first, op::READ, "entry {i}");
        }
        m.stop(d, &w).unwrap();
    });
}

#[test]
fn the_image_reports_no_retired_capability() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let m = start(d, &w, Mover::B);
        let caps = d.read32(&w, m.tile(), Mover::B.at(dm::CAPS)).unwrap();
        assert_ne!(caps & dm::caps::VALID, 0, "caps {caps:#x}");
        // Bits 0 and 1: the fast read mode and its guard, retired.
        assert_eq!(caps & 0b11, 0, "caps {caps:#x}");
        m.stop(d, &w).unwrap();
    });
}

/// The card checks before running: the retired op that reaches it is an unknown op, refused with
/// `MoverError::OP` before any NIU write, and the mover survives.
#[test]
fn the_retired_op_is_refused_by_the_host_and_by_the_card() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let mut m = start(d, &w, Mover::B);
        let t = m.tile();
        let data = source(d, &w, &w4);
        d.l1_write(&w, t, u64::from(L1_AT), &[POISON; 4096])
            .unwrap();
        // The host refuses it first, with the code the card gives.
        let r = m.run_list(d, &w, &[retired()]);
        assert!(
            matches!(r, Err(DmError::Invalid(dm::MoverError::OP))),
            "{r:?}"
        );
        // Sent past the host altogether (`enqueue_raw` trusts its caller).
        let n = m.enqueue_raw(d, &w, &[retired()]).unwrap();
        let r = m.wait_for(d, &w, n);
        assert!(
            matches!(r, Err(DmError::Queued { code, .. }) if code == dm::MoverError::OP.word()),
            "the card answered {r:?}"
        );
        let mut back = [0u8; 4096];
        d.l1_read(&w, t, u64::from(L1_AT), &mut back).unwrap();
        assert!(
            back.iter().all(|&b| b == POISON),
            "the card ran the retired op"
        );
        m.stop(d, &w).unwrap();
        // The control, and the mover's survival: a restarted mover runs the plain read.
        let mut m = start(d, &w, Mover::B);
        m.run_list(d, &w, &[plain(0, 0, GOOD_AT as u32, L1_AT, 4096)])
            .unwrap();
        d.l1_read(&w, t, u64::from(L1_AT), &mut back).unwrap();
        assert!(back[..] == data[..]);
        m.stop(d, &w).unwrap();
    });
}
