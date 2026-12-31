//! The push into an Ethernet tile (`docs/guide/multi-card.md`): a Tensix NC writes into an
//! enabled Ethernet tile's L1 and credits it, on NoC #1 -- how producers will
//! fill an E1 ring's TX slots and ring its doorbell (`tt_isa::eth::mover::ring`).
//! ttsim and silicon (card 0 alone: one chip, no link used, every target's E1
//! parked first).
//!
//! The claims:
//! - **The coordinate is the tile's own.** An Ethernet tile is named on NoC #1
//!   by its translated coordinate (`EthTile::translated`, `(20 + rank, 25)` in
//!   endpoint order): the raw row-1 coordinate is NoC #0's only. Each enabled
//!   tile's `NOC_ID_LOGICAL` on NIU #1 (and #0) reads it before anything is
//!   written (silicon runs this test first, reads only).
//! - **The bytes land, and nothing else moves.** NC's `WRITE_L1` of 64 B to 16
//!   KiB at three 16-byte skews into two tiles' TX slots, and a `CREDIT` of
//!   each one's doorbell (`ring::READY`), leave the slots holding the source
//!   bytes where written and the poison elsewhere, the doorbell counted, and a
//!   third tile untouched.
//! - **The host refuses** an Ethernet entry before `set_eth_writes` names the
//!   tile, a tile it does not name, one on NoC #0 or alternating writes, the
//!   entries on B, and a tile with no translated coordinate (ttsim's E12, E13).
//! - **The tile refuses by itself** (sent raw, past the host): the write or
//!   credit through NoC #0 or alternating, on B, outside the TX slots (RX
//!   slots, the mailbox, firmware L1), a credit of any word but the doorbell,
//!   a coordinate just outside the translated Ethernet row, and a read
//!   (`READ_L1`) of one. Nothing is written for any of them.

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::{self, op, Mover};
use tt_isa::eth::{mover::ring, EthTile, Ethernet};
use tt_isa::noc::niu;
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, DmError, EthWrites, WriteNoc};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev, ON_SILICON};

const POISON: u8 = 0x5A;
/// The source, in the gate tile's arena.
const SRC: u32 = 0x4_0000;
/// Bytes of each target's TX slots poisoned and checked.
const SPAN: u64 = 48 << 10;
/// Lengths written, each at the next 64-byte boundary.
const LENS: [u32; 4] = [64, 1040, 16384, 8256];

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

/// The chip's Ethernet tiles: from ARC on silicon; ttsim's are all present.
fn ethernet(d: &mut Dev<'_>, w: &Window) -> Ethernet {
    if ON_SILICON {
        d.ethernet_grid(w).unwrap()
    } else {
        Ethernet::FULL
    }
}

/// Three enabled tiles with a translated coordinate: two written, one not.
fn targets(g: &Ethernet) -> [EthTile; 3] {
    let t: Vec<EthTile> = g
        .tiles()
        .filter_map(|x| g.tile(x))
        .filter(|t| t.translated().is_some())
        .take(3)
        .collect();
    [t[0], t[1], t[2]]
}

fn start(d: &mut Dev<'_>, w: &Window, mover: Mover) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).unwrap();
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let image = match mover {
        Mover::B => tt_firmware_images::DM_B.1,
        _ => tt_firmware_images::DM_NC.1,
    };
    DataMover::start_on(d, w, t, &dram, mover, image).unwrap()
}

/// Park each target's E1 (quiesced, if one runs), then poison its TX slots and
/// zero its doorbell.
fn prepare(d: &mut Dev<'_>, w: &Window, tiles: &[EthTile]) {
    for &t in tiles {
        tt_kernels::link::park_quiesced(d, w, t).unwrap();
        d.eth_write_fenced(w, t, ring::TX_SLOTS, &vec![POISON; SPAN as usize])
            .unwrap();
        d.eth_write_fenced(w, t, ring::READY, &[0; 16]).unwrap();
    }
}

fn slots(d: &mut Dev<'_>, w: &Window, t: EthTile) -> Vec<u8> {
    let mut got = vec![0u8; SPAN as usize];
    d.read(w, t.coord(), ring::TX_SLOTS, &mut got).unwrap();
    got
}

fn ready(d: &mut Dev<'_>, w: &Window, t: EthTile) -> u32 {
    d.read32(w, t.coord(), ring::READY).unwrap()
}

fn xy(t: EthTile) -> (u32, u32) {
    let (x, y) = t.translated().unwrap();
    (u32::from(x), u32::from(y))
}

/// The entries writing `LENS` from the source into `t`'s TX slots at `skew`,
/// then one credit of its doorbell, and the bytes the slots should hold.
fn writes_to(t: EthTile, src: &[u8], skew: u32, from0: u32) -> (Vec<[u32; 8]>, Vec<u8>) {
    let (x, y) = xy(t);
    let mut want = vec![POISON; SPAN as usize];
    let mut list = Vec::new();
    let (mut from, mut to) = (from0 + skew, ring::TX_SLOTS as u32 + skew);
    for len in LENS {
        list.push([op::WRITE_L1, x, y, to, from, len, 0, 0]);
        let at = (u64::from(to) - ring::TX_SLOTS) as usize;
        let s = (from - SRC) as usize;
        want[at..at + len as usize].copy_from_slice(&src[s..s + len as usize]);
        from += len.next_multiple_of(64);
        to += len.next_multiple_of(64);
    }
    list.push([op::CREDIT, x, y, ring::READY as u32, 1, 0, 0, 0]);
    (list, want)
}

fn first_difference(got: &[u8], want: &[u8]) -> Option<usize> {
    got.iter().zip(want).position(|(a, b)| a != b)
}

#[test]
fn the_translated_coordinate_is_the_tiles_own() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let g = ethernet(d, &w);
        let mut checked = 0;
        for x in g.tiles() {
            let t = g.tile(x).unwrap();
            let id = |d: &mut Dev<'_>, base: u64| {
                let v = d.read32(&w, t.coord(), base + niu::NOC_ID_LOGICAL).unwrap();
                ((v & 0x3F) as u8, ((v >> 6) & 0x3F) as u8)
            };
            let (n0, n1) = (id(d, niu::NOC0_BASE), id(d, niu::NOC1_BASE));
            println!(
                "MEASURE eth x={x:2} translated={:?} NOC_ID_LOGICAL noc0={n0:?} noc1={n1:?}",
                t.translated()
            );
            if let Some(c) = t.translated() {
                assert_eq!(n1, c, "tile at raw x {x}: NIU #1 names it otherwise");
                assert_eq!(n0, c, "tile at raw x {x}: NIU #0 names it otherwise");
                checked += 1;
            }
        }
        assert_eq!(checked, 12, "twelve translated tiles");
    });
}

#[test]
fn nc_writes_and_credits_an_ethernet_tiles_ring_on_noc1() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let g = ethernet(d, &w);
        let [a, b, bystander] = targets(&g);
        let mut nc = start(d, &w, Mover::NC);
        nc.set_write_noc(d, &w, WriteNoc::Noc1).unwrap();
        nc.set_eth_writes(EthWrites::of(&[a, b]).unwrap()).unwrap();
        let src = pattern(64 << 10, 0x292);
        let gate = nc.tile();
        d.l1_write(&w, gate, u64::from(SRC), &src).unwrap();
        for (round, skew) in [0u32, 16, 48].into_iter().enumerate() {
            prepare(d, &w, &[a, b, bystander]);
            let (mut list, want_a) = writes_to(a, &src, skew, SRC);
            let (l, want_b) = writes_to(b, &src, skew, SRC);
            list.extend(l);
            nc.run_list(d, &w, &list).unwrap();
            for (t, want) in [(a, &want_a), (b, &want_b)] {
                let got = slots(d, &w, t);
                assert!(
                    first_difference(&got, want).is_none(),
                    "round {round}, skew {skew}: tile {:?} differs at byte {:?} of its TX slots",
                    t.translated(),
                    first_difference(&got, want)
                );
                assert_eq!(
                    ready(d, &w, t),
                    1,
                    "round {round}: tile {:?}'s doorbell",
                    t.translated()
                );
            }
            assert!(
                slots(d, &w, bystander).iter().all(|&v| v == POISON),
                "the bystander {:?} was written",
                bystander.translated()
            );
            assert_eq!(ready(d, &w, bystander), 0);
        }
        // Credits add, modulo 2^32, as a channel's counts do.
        let (x, y) = xy(a);
        let credit = |v: u32| [op::CREDIT, x, y, ring::READY as u32, v, 0, 0, 0];
        nc.run_list(d, &w, &[credit(2), credit(u32::MAX)]).unwrap();
        assert_eq!(ready(d, &w, a), 2);
        nc.stop(d, &w).unwrap();
    });
}

#[test]
fn the_host_refuses_what_no_ring_names() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let g = ethernet(d, &w);
        let [a, b, _] = targets(&g);
        let (ax, ay) = xy(a);
        let write = [op::WRITE_L1, ax, ay, ring::TX_SLOTS as u32, SRC, 64, 0, 0];
        let credit = [op::CREDIT, ax, ay, ring::READY as u32, 1, 0, 0, 0];
        let refused = |r: Result<(), DmError>, what: &str| match r {
            Err(DmError::Invalid(e)) => e.word(),
            other => panic!("the host took {what}: {other:?}"),
        };
        let mut nc = start(d, &w, Mover::NC);
        nc.set_write_noc(d, &w, WriteNoc::Noc1).unwrap();
        for e in [write, credit] {
            assert_eq!(
                refused(nc.run_list(d, &w, &[e]), "no tile named"),
                dm::MoverError::RANGE.word()
            );
        }
        nc.set_eth_writes(EthWrites::of(&[b]).unwrap()).unwrap();
        for e in [write, credit] {
            assert_eq!(
                refused(nc.run_list(d, &w, &[e]), "a tile not named"),
                dm::MoverError::RANGE.word()
            );
        }
        nc.set_eth_writes(EthWrites::of(&[a]).unwrap()).unwrap();
        for noc in [WriteNoc::Noc0, WriteNoc::Alternate] {
            nc.set_write_noc(d, &w, noc).unwrap();
            for e in [write, credit] {
                assert_eq!(
                    refused(nc.run_list(d, &w, &[e]), "NoC #0"),
                    dm::MoverError::DIRECTION.word(),
                    "{noc:?}"
                );
            }
        }
        nc.stop(d, &w).unwrap();
        let mut b_mover = start(d, &w, Mover::B);
        assert!(matches!(
            b_mover.set_eth_writes(EthWrites::of(&[a]).unwrap()),
            Err(DmError::Invalid(e)) if e == dm::MoverError::DIRECTION
        ));
        assert_eq!(
            refused(b_mover.run_list(d, &w, &[credit]), "a credit on B"),
            dm::MoverError::DIRECTION.word()
        );
        b_mover.stop(d, &w).unwrap();
        // No translated coordinate, no name: ttsim's E12 and E13 (raw X 7, 10).
        if !ON_SILICON {
            let e12 = Ethernet::FULL.tile(7).unwrap();
            assert!(EthWrites::of(&[a, e12]).is_none());
        }
        // A harvested endpoint has no tile at all (the cards' E5 and E8).
        let cards = Ethernet::from_enabled_mask(0x3edf).unwrap();
        assert!(cards.tile(14).is_none() && cards.tile(5).is_none());
    });
}

#[test]
fn the_tile_refuses_an_ethernet_entry_by_itself() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let g = ethernet(d, &w);
        let [a, _, _] = targets(&g);
        let (x, y) = xy(a);
        let slot = ring::TX_SLOTS as u32;
        let ready_word = ring::READY as u32;
        let write = |x: u32, y: u32, to: u32| [op::WRITE_L1, x, y, to, SRC, 64, 0, 0];
        let credit = |addr: u32| [op::CREDIT, x, y, addr, 1, 0, 0, 0];
        type Case = (&'static str, [u32; 8], u32, Mover, WriteNoc);
        let n1 = WriteNoc::Noc1;
        let bad: [Case; 13] = [
            (
                "a write through NoC #0",
                write(x, y, slot),
                dm::MoverError::DIRECTION.word(),
                Mover::NC,
                WriteNoc::Noc0,
            ),
            (
                "a credit through NoC #0",
                credit(ready_word),
                dm::MoverError::DIRECTION.word(),
                Mover::NC,
                WriteNoc::Noc0,
            ),
            (
                "a write, writes alternating",
                write(x, y, slot),
                dm::MoverError::DIRECTION.word(),
                Mover::NC,
                WriteNoc::Alternate,
            ),
            (
                "a credit on B",
                credit(ready_word),
                dm::MoverError::DIRECTION.word(),
                Mover::B,
                WriteNoc::Noc0,
            ),
            (
                "a write on B",
                write(x, y, slot),
                dm::MoverError::DIRECTION.word(),
                Mover::B,
                WriteNoc::Noc0,
            ),
            (
                "into the RX slots",
                write(x, y, ring::RX_SLOTS as u32),
                dm::MoverError::ALIGNMENT.word(),
                Mover::NC,
                n1,
            ),
            (
                "into the mailbox",
                write(x, y, ring::READY as u32),
                dm::MoverError::ALIGNMENT.word(),
                Mover::NC,
                n1,
            ),
            (
                "into firmware L1",
                write(x, y, 0x7_2000),
                dm::MoverError::ALIGNMENT.word(),
                Mover::NC,
                n1,
            ),
            (
                "across the TX slots' end",
                write(x, y, (ring::RX_SLOTS - 32) as u32),
                dm::MoverError::ALIGNMENT.word(),
                Mover::NC,
                n1,
            ),
            (
                "a credit of another word",
                credit(ring::TX_ACKED as u32),
                dm::MoverError::ALIGNMENT.word(),
                Mover::NC,
                n1,
            ),
            (
                "left of the row",
                write(19, y, slot),
                dm::MoverError::RANGE.word(),
                Mover::NC,
                n1,
            ),
            (
                "below the row",
                write(x, 24, slot),
                dm::MoverError::RANGE.word(),
                Mover::NC,
                n1,
            ),
            (
                "a read of one",
                [op::READ_L1, x, y, slot, SRC, 64, 0, 0],
                dm::MoverError::RANGE.word(),
                Mover::B,
                WriteNoc::Noc0,
            ),
        ];
        for (what, entry, code, mover, noc) in bad {
            // A fresh mover each time: a refused list stops the one it was sent to.
            let mut m = start(d, &w, mover);
            if mover == Mover::NC {
                m.set_write_noc(d, &w, noc).unwrap();
            }
            prepare(d, &w, &[a]);
            let n = m.enqueue_raw(d, &w, &[entry]).unwrap();
            let got = m.wait_for(d, &w, n);
            assert!(
                matches!(got, Err(DmError::Queued { code: c, .. }) if c == code),
                "the tile took {what}: {got:?}"
            );
            assert!(
                slots(d, &w, a).iter().all(|&v| v == POISON),
                "{what}: the TX slots were written"
            );
            assert_eq!(ready(d, &w, a), 0, "{what}: the doorbell moved");
            m.stop(d, &w).unwrap();
        }
    });
}

/// `silicon_bench_eth_ring::nc_write_rate`'s list that did not finish on silicon
/// (`1795977270`: one NC writing 16 KiB into an Ethernet tile's TX slots and
/// crediting its doorbell after every page, 240 pages in one list, the E1 held
/// in reset): on ttsim it finishes, every credit counted.
#[test]
fn a_long_list_of_writes_and_credits_into_a_parked_e1_finishes() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let g = ethernet(d, &w);
        let [a, _, _] = targets(&g);
        prepare(d, &w, &[a]);
        let mut nc = start(d, &w, Mover::NC);
        nc.set_write_noc(d, &w, WriteNoc::Noc1).unwrap();
        nc.set_eth_writes(EthWrites::of(&[a]).unwrap()).unwrap();
        let gate = nc.tile();
        d.l1_write(&w, gate, u64::from(SRC), &pattern(16384, 0x297))
            .unwrap();
        let (x, y) = xy(a);
        let mut list = Vec::new();
        for k in 0..240u32 {
            let to = ring::TX_SLOTS as u32 + (k % 2) * 16384;
            list.push([op::WRITE_L1, x, y, to, SRC, 16384, 0, 0]);
            list.push([op::CREDIT, x, y, ring::READY as u32, 1, 0, 0, 0]);
        }
        nc.run_list(d, &w, &list).unwrap();
        assert_eq!(ready(d, &w, a), 240);
        nc.stop(d, &w).unwrap();
    });
}

/// A list the host must enable (`DataMover::enqueue_held`: held at a gate the
/// host opens after queueing) and a list queued behind it that does not fit
/// the mover's 512-entry ring: refused by name (`DmError::RingFull`), not left
/// waiting for a list that cannot finish (the deadlock two silicon benches hit,
/// `1795977270`, `-504`). Once the gate is open (`release_held`), the same list
/// queues and both finish.
#[test]
fn a_list_behind_a_held_list_that_does_not_fit_is_refused_by_name() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let mut nc = start(d, &w, Mover::NC);
        let gate = nc.tile();
        let word = dm::credit_word(6);
        d.write_fenced(&w, gate, u64::from(word), &[0; 16]).unwrap();
        // 400 entries held at the gate (credits of a local word: no peer).
        let mut held = vec![[op::WAIT_CREDIT, word, 1, 0, 0, 0, 0, 0]];
        let me = (u32::from(gate.x()), u32::from(gate.y()));
        nc.set_l1_writes(tt_kernels::dm::L1Writes {
            tiles: vec![(gate.x(), gate.y())],
            ..Default::default()
        })
        .unwrap();
        let count = dm::credit_word(5);
        d.write_fenced(&w, gate, u64::from(count), &[0; 16])
            .unwrap();
        for _ in 0..399 {
            held.push([op::CREDIT, me.0, me.1, count, 1, 0, 0, 0]);
        }
        let n = nc.enqueue_held(d, &w, &held).unwrap();
        // 200 more do not fit beside it: refused, naming the ring and the list.
        let more = vec![[op::CREDIT, me.0, me.1, count, 1, 0, 0, 0]; 200];
        match nc.enqueue(d, &w, &more) {
            Err(DmError::RingFull { need, ring, held }) => {
                assert_eq!((need, ring, held), (200, dm::LIST_MAX, n));
            }
            other => panic!("queued behind a held list: {other:?}"),
        }
        // A second held list that does not fit is refused the same way.
        assert!(matches!(
            nc.enqueue_held(d, &w, &more),
            Err(DmError::RingFull { .. })
        ));
        // The gate opened, the same list queues (waiting for room) and both finish.
        d.write32(&w, gate, u64::from(word), 1).unwrap();
        nc.release_held(n);
        let m = nc.enqueue(d, &w, &more).unwrap();
        nc.wait_for(d, &w, m).unwrap();
        assert_eq!(d.read32(&w, gate, u64::from(count)).unwrap(), 599);
        nc.stop(d, &w).unwrap();
    });
}
