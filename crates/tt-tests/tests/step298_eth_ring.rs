//! Z1 of `docs/proposals/zero-copy.md`, dual-chip simulator: E1's ring mode
//! (`tt_isa::eth::mover::ring`), `depth` slots each way, several pages in
//! flight, persistent descriptors, no host in the loop per page.
//!
//! The claims:
//! - **Pages arrive in order, bit for bit**, at depths 1, 2 and 8 and slots of
//!   4, 16 and 32 KiB (a slot over one TT-link command), each pulled by E1 from a Tensix tile in two pieces and
//!   written out in two (in the other order), the last page signalling once;
//!   then again, the list **not reloaded**, with new data: page `k` of the
//!   second run is entry `k % len`.
//! - **GDDR to GDDR**, four channels a page each way.
//! - **A Tensix producer pushes** (`channel::Ring::eth`: NC's `WRITE_L1` into the
//!   TX slots and `CREDIT` of the doorbell, Z0 d) through a ring of depth 2,
//!   waiting on the `freed` word E1 credits as slots come back: seven pages,
//!   bit for bit, from one producer list.
//! - **Negative controls:** a page whose doorbell credit is withheld does not go
//!   (the wait is `RingStalled`, naming the doorbell, and the destination keeps
//!   its sentinel), and goes once credited; a record for the wrong page, or
//!   naming the wrong slot, stops the receiver with `error::RING_ORDER` (forged
//!   by the host, ttsim only); the host refuses malformed pages and a reload of
//!   a busy ring, and `Ring::check_send` a producer that credits early.

#![cfg(not(feature = "silicon"))]

use tt_device::{tlb::WindowKind, Device, Window};
use tt_isa::dm::Mover as DmMover;
use tt_isa::eth::{mover, mover::ring, Ethernet};
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::channel::Ring;
use tt_kernels::dm::{DataMover, EthWrites, WriteNoc};
use tt_kernels::link::{
    Dest, Dir, Doorbell, Fill, Link, LinkError, Mover, RingGeometry, RingPage, Signal, Source,
};
use tt_ttsim::{fork_scope, Simulator};

type Dev<'a> = Device<tt_ttsim::LibTtsim<'a>>;

/// `bh_x2`'s two links, `(chip 0 x, chip 1 x)`, as `step13_ethernet` measured them.
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

fn link(i: usize) -> Link {
    let t = |x| Ethernet::FULL.tile(x).unwrap();
    Link {
        a: t(LINKS[i].0),
        b: t(LINKS[i].1),
    }
}

fn tensix(x: u8, y: u8) -> NocCoord<Noc0> {
    assert!(tt_isa::noc::grid::is_tensix_geometry(x, y));
    NocCoord::new(x, y).unwrap()
}

/// A credit word (`tt_isa::dm::credit_addr`).
const SINK: u32 = tt_isa::dm::CREDITS as u32;
const SRC: u32 = 0x4_0000;
const DST: u32 = 0x4_0000;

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

#[track_caller]
fn in_two_chips(f: impl FnOnce(&mut Dev<'_>, &Window, &mut Dev<'_>, &Window)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let mut ts = sim.transports().into_iter();
        let mut a = Device::open(ts.next().unwrap()).unwrap();
        let mut b = Device::open(ts.next().unwrap()).unwrap();
        let wa = a.alloc_window(WindowKind::TwoMib).unwrap();
        let wb = b.alloc_window(WindowKind::TwoMib).unwrap();
        f(&mut a, &wa, &mut b, &wb);
    }) {
        panic!("{e}");
    }
}

fn read(d: &mut Dev<'_>, w: &Window, c: NocCoord<Noc0>, addr: u64, len: usize) -> Vec<u8> {
    let mut got = vec![0u8; len];
    d.read(w, c, addr, &mut got).unwrap();
    got
}

/// `n` pages of `len` bytes pulled from `src` (two pieces each) and written out
/// to `dst` at the same offsets (two pieces, second half first); the last
/// signals `sink`.
fn tensix_pages(
    n: u32,
    len: u32,
    src: NocCoord<Noc0>,
    dst: NocCoord<Noc0>,
    sink: NocCoord<Noc0>,
) -> Vec<RingPage> {
    let half = len / 2;
    (0..n)
        .map(|k| {
            let (s, d) = (SRC + k * len, DST + k * len);
            RingPage {
                fill: Fill::Pieces(vec![
                    (Source::Tensix(src, s), 0, half),
                    (Source::Tensix(src, s + half), half, half),
                ]),
                len,
                out: vec![
                    (half, half, Dest::Tensix(dst, d + half)),
                    (0, half, Dest::Tensix(dst, d)),
                ],
                signal: if k + 1 == n {
                    Signal::Tensix(sink, SINK)
                } else {
                    Signal::None
                },
            }
        })
        .collect()
}

#[test]
fn pulled_pages_arrive_in_order_and_a_loaded_list_serves_every_run() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        for (depth, slot) in [
            (1u32, 4096u32),
            (2, 16384),
            (8, 4096),
            (8, 16384),
            (4, 32768),
            (32, 4096),
            (16, 8192),
        ] {
            let g = RingGeometry {
                depth,
                slot_bytes: slot,
            };
            let n = (2 * depth + 1).min(17);
            let bytes = (n * slot) as usize;
            b.write_fenced(wb, sink, u64::from(SINK), &[0; 16]).unwrap();
            let mut m =
                Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
            let pages = tensix_pages(n, slot, src, dst, sink);
            m.load_ring(a, wa, b, wb, Dir::AToB, Doorbell::Ready, None, &pages)
                .unwrap();
            for run in 0..2u32 {
                let data = pattern(bytes, 0x293 + run + depth * 7 + slot);
                a.write_fenced(wa, src, u64::from(SRC), &data).unwrap();
                b.write_fenced(wb, dst, u64::from(DST), &vec![0xEE; bytes])
                    .unwrap();
                m.ring_ready(a, wa, Dir::AToB, (run + 1) * n).unwrap();
                m.wait_ring(a, wa, b, wb, Dir::AToB, (run + 1) * n)
                    .unwrap_or_else(|e| panic!("depth {depth}, slot {slot}, run {run}: {e}"));
                m.wait_word(b, wb, link(0).b, sink, u64::from(SINK), run + 1)
                    .unwrap();
                let got = read(b, wb, dst, u64::from(DST), bytes);
                assert!(
                    got == data,
                    "depth {depth}, slot {slot}, run {run}: differs at byte {:?}",
                    got.iter().zip(&data).position(|(x, y)| x != y)
                );
                assert_eq!(b.read32(wb, sink, u64::from(SINK)).unwrap(), run + 1);
            }
            let s = Mover::ring_state(a, wa, link(0).a).unwrap();
            assert_eq!((s.filled, s.sent, s.acked), (2 * n, 2 * n, 2 * n));
        }
    });
}

#[test]
fn gddr_pages_cross_the_cards() {
    in_two_chips(|a, wa, b, wb| {
        let sink = tensix(2, 3);
        let (ga, gb) = (a.dram_grid(wa).unwrap(), b.dram_grid(wb).unwrap());
        let g = RingGeometry {
            depth: 4,
            slot_bytes: 16384,
        };
        let mut pages = Vec::new();
        let mut want = Vec::new();
        for k in 0..6u32 {
            let mut fill = Vec::new();
            let mut out = Vec::new();
            for i in 0..4u32 {
                let (sc, dc) = (((k + i) % 8) as u8, ((k * 3 + i) % 8) as u8);
                let at = 0x40_0000 + u64::from(k * 4 + i) * 4096;
                let src = ga.channel(sc).unwrap().range(at, 4096).unwrap();
                let dst = gb.channel(dc).unwrap().range(at + 0x10_0000, 4096).unwrap();
                let data = pattern(4096, 0x900 + k * 4 + i);
                a.dram_write(wa, src, &data).unwrap();
                b.dram_write(wb, dst, &vec![0xEE; 4096]).unwrap();
                fill.push((Source::Dram(src), i * 4096, 4096));
                out.push((i * 4096, 4096, Dest::Dram(dst)));
                want.push((dst, data));
            }
            pages.push(RingPage {
                fill: Fill::Pieces(fill),
                len: 16384,
                out,
                signal: Signal::Tensix(sink, SINK),
            });
        }
        b.write_fenced(wb, sink, u64::from(SINK), &[0; 16]).unwrap();
        let mut m =
            Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
        m.load_ring(a, wa, b, wb, Dir::AToB, Doorbell::Ready, None, &pages)
            .unwrap();
        m.ring_ready(a, wa, Dir::AToB, 6).unwrap();
        m.wait_ring(a, wa, b, wb, Dir::AToB, 6).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(SINK), 6)
            .unwrap();
        for (i, (dst, data)) in want.iter().enumerate() {
            let mut got = vec![0u8; 4096];
            b.dram_read(wb, *dst, &mut got).unwrap();
            assert!(&got == data, "piece {i}");
        }
    });
}

#[test]
fn a_tensix_producer_pushes_pages_through_a_ring_of_depth_two() {
    in_two_chips(|a, wa, b, wb| {
        let (producer, dst, sink) = ((3u8, 4u8), tensix(6, 7), tensix(2, 3));
        let g = RingGeometry {
            depth: 2,
            slot_bytes: 8192,
        };
        const PAGES: u32 = 7;
        let freed = tt_isa::dm::credit_word(5);
        let bytes = (PAGES * g.slot_bytes) as usize;
        let data = pattern(bytes, 0x2930);
        let p = tensix(producer.0, producer.1);
        a.write_fenced(wa, p, u64::from(SRC), &data).unwrap();
        a.write_fenced(wa, p, u64::from(freed), &[0; 16]).unwrap();
        b.write_fenced(wb, dst, u64::from(DST), &vec![0xEE; bytes])
            .unwrap();
        b.write_fenced(wb, sink, u64::from(SINK), &[0; 16]).unwrap();
        let mut m =
            Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
        let pages: Vec<RingPage> = (0..PAGES)
            .map(|k| RingPage {
                fill: Fill::Pushed,
                len: g.slot_bytes,
                out: vec![(0, g.slot_bytes, Dest::Tensix(dst, DST + k * g.slot_bytes))],
                signal: Signal::Tensix(sink, SINK),
            })
            .collect();
        m.load_ring(
            a,
            wa,
            b,
            wb,
            Dir::AToB,
            Doorbell::Ready,
            Some((p, freed)),
            &pages,
        )
        .unwrap();
        // The producer: channel::Ring's protocol, unchanged, into E1's slots.
        let r = Ring::eth(producer, link(0).a, g, freed).unwrap();
        let mut list = Vec::new();
        for k in 0..PAGES {
            list.extend(r.send(k, SRC + k * g.slot_bytes).unwrap());
        }
        r.check_send(&list).unwrap();
        let dram = a.dram_grid(wa).unwrap();
        let mut nc =
            DataMover::start_on(a, wa, p, &dram, DmMover::NC, tt_firmware_images::DM_NC.1).unwrap();
        nc.set_write_noc(a, wa, WriteNoc::Noc1).unwrap();
        nc.set_eth_writes(EthWrites::of(&[link(0).a]).unwrap())
            .unwrap();
        nc.run_list(a, wa, &list).unwrap();
        m.wait_ring(a, wa, b, wb, Dir::AToB, PAGES).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(SINK), PAGES)
            .unwrap();
        assert!(read(b, wb, dst, u64::from(DST), bytes) == data);
        // Every slot credited back to the producer: E1 credits as it sees
        // each acknowledgement, which may be after the host saw the last.
        m.wait_word(a, wa, link(0).a, p, u64::from(freed), PAGES)
            .unwrap();
        a.tick(100_000);
        assert_eq!(a.read32(wa, p, u64::from(freed)).unwrap(), PAGES);
        nc.stop(a, wa).unwrap();
        // A producer that credits a page before all its bytes are written.
        let mut early = r.send(0, SRC).unwrap();
        let credit = early.pop().unwrap();
        early.insert(0, credit);
        assert!(r.check_send(&early).is_err());
    });
}

#[test]
fn a_page_whose_credit_is_withheld_stalls_with_the_doorbell_named() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        let g = RingGeometry {
            depth: 4,
            slot_bytes: 4096,
        };
        let n = 5u32;
        let bytes = (n * g.slot_bytes) as usize;
        let data = pattern(bytes, 0x2931);
        a.write_fenced(wa, src, u64::from(SRC), &data).unwrap();
        b.write_fenced(wb, dst, u64::from(DST), &vec![0xEE; bytes])
            .unwrap();
        b.write_fenced(wb, sink, u64::from(SINK), &[0; 16]).unwrap();
        let mut m =
            Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
        m.load_ring(
            a,
            wa,
            b,
            wb,
            Dir::AToB,
            Doorbell::Ready,
            None,
            &tensix_pages(n, g.slot_bytes, src, dst, sink),
        )
        .unwrap();
        m.ring_ready(a, wa, Dir::AToB, n - 1).unwrap();
        match m.wait_ring(a, wa, b, wb, Dir::AToB, n) {
            Err(e @ LinkError::RingStalled { .. }) => {
                let LinkError::RingStalled {
                    sender, receiver, ..
                } = &e
                else {
                    unreachable!()
                };
                assert_eq!(
                    (sender.ready, sender.sent, receiver.done),
                    (n - 1, n - 1, n - 1)
                );
                assert!(e.to_string().contains("doorbell"), "{e}");
            }
            other => panic!("a withheld credit: {other:?}"),
        }
        let last = (n - 1) as usize * g.slot_bytes as usize;
        let got = read(b, wb, dst, u64::from(DST), bytes);
        assert!(got[..last] == data[..last]);
        assert!(got[last..].iter().all(|&v| v == 0xEE));
        // The page goes once credited.
        m.ring_ready(a, wa, Dir::AToB, n).unwrap();
        m.wait_ring(a, wa, b, wb, Dir::AToB, n).unwrap();
        assert!(read(b, wb, dst, u64::from(DST), bytes) == data);
    });
}

#[test]
fn a_record_out_of_order_stops_the_receiver() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        let g = RingGeometry {
            depth: 4,
            slot_bytes: 4096,
        };
        let slot = |k: u64| (ring::RX_SLOTS + k * u64::from(g.slot_bytes)) as u32;
        // [seq, len, entry, slot address, 0, 0, 0, seq]: page 3's record in
        // page 1's slot, and page 1's naming slot 1.
        let forged: [(&str, [u32; 8]); 3] = [
            ("another page's record", [3, 4096, 2, slot(2), 0, 0, 0, 3]),
            ("the wrong slot", [1, 4096, 0, slot(1), 0, 0, 0, 1]),
            ("the wrong entry", [1, 4096, 3, slot(0), 0, 0, 0, 1]),
        ];
        for (what, rec) in forged {
            let mut m =
                Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
            m.load_ring(
                a,
                wa,
                b,
                wb,
                Dir::AToB,
                Doorbell::Ready,
                None,
                &tensix_pages(4, g.slot_bytes, src, dst, sink),
            )
            .unwrap();
            let bytes: Vec<u8> = rec.iter().flat_map(|w| w.to_le_bytes()).collect();
            b.eth_write_fenced(wb, link(0).b, ring::RX_RECORDS, &bytes)
                .unwrap();
            match m.wait_ring(a, wa, b, wb, Dir::AToB, 1) {
                Err(LinkError::Mover { code }) => {
                    assert_eq!(code, mover::error::RING_ORDER, "{what}")
                }
                other => panic!("{what}: {other:?}"),
            }
        }
    });
}

#[test]
fn the_host_refuses_malformed_pages_and_a_busy_reload() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        assert!(Mover::start_ring(
            a,
            wa,
            b,
            wb,
            link(0),
            tt_firmware_images::ETH_E1,
            RingGeometry {
                depth: 33,
                slot_bytes: 4096
            }
        )
        .is_err());
        let g = RingGeometry {
            depth: 2,
            slot_bytes: 4096,
        };
        let mut m =
            Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
        let good = tensix_pages(1, 4096, src, dst, sink);
        let mut bad: Vec<(&str, RingPage)> = Vec::new();
        let mut p = good[0].clone();
        p.len = 8192;
        bad.push(("a page past its slot", p));
        let mut p = good[0].clone();
        p.fill = Fill::Pieces(vec![(Source::Tensix(src, SRC), 4080, 32)]);
        bad.push(("a piece past its page", p));
        let mut p = good[0].clone();
        p.out = vec![(0, 4096, Dest::Landed)];
        bad.push(("a write-out to no place", p));
        let mut p = good[0].clone();
        p.signal = Signal::PartnerReady;
        bad.push(("a self signal", p));
        let ga = a.dram_grid(wa).unwrap();
        let mut p = good[0].clone();
        p.fill = Fill::Pieces(vec![(
            Source::Dram(ga.channel(0).unwrap().range(0x40_0010, 4096 - 64).unwrap()),
            0,
            4096 - 64,
        )]);
        bad.push(("a GDDR piece out of congruence", p));
        for (what, page) in bad {
            assert!(
                matches!(
                    m.load_ring(a, wa, b, wb, Dir::AToB, Doorbell::Ready, None, &[page]),
                    Err(LinkError::Invalid(_))
                ),
                "{what}"
            );
        }
        // Busy: pages credited and not yet sent refuse a reload (ttsim moves
        // only when ticked, so none has gone when the host asks).
        m.load_ring(a, wa, b, wb, Dir::AToB, Doorbell::Ready, None, &good)
            .unwrap();
        m.ring_ready(a, wa, Dir::AToB, 2).unwrap();
        assert!(matches!(
            m.load_ring(a, wa, b, wb, Dir::AToB, Doorbell::Ready, None, &good),
            Err(LinkError::Invalid(_))
        ));
        m.wait_ring(a, wa, b, wb, Dir::AToB, 2).unwrap();
        m.load_ring(a, wa, b, wb, Dir::AToB, Doorbell::Ready, None, &good)
            .unwrap();
    });
}

/// Push in batches (`Ring::send_batch`, Z1 stage 2): the producer writes
/// several pages and credits E1's doorbell once for them all (a credit's T7
/// wait for its writes is paid once a batch); E1 sends them as one batch
/// under one record where they are contiguous. Twelve pages through depth 4
/// in batches of 2 and 4, bit for bit, the producer's `freed` count exact.
#[test]
fn a_tensix_producer_pushes_pages_in_batches() {
    in_two_chips(|a, wa, b, wb| {
        let (producer, dst, sink) = ((3u8, 4u8), tensix(6, 7), tensix(2, 3));
        let g = RingGeometry {
            depth: 4,
            slot_bytes: 4096,
        };
        const PAGES: u32 = 12;
        let freed = tt_isa::dm::credit_word(5);
        let bytes = (PAGES * g.slot_bytes) as usize;
        let data = pattern(bytes, 0x2988);
        let p = tensix(producer.0, producer.1);
        a.write_fenced(wa, p, u64::from(SRC), &data).unwrap();
        a.write_fenced(wa, p, u64::from(freed), &[0; 16]).unwrap();
        b.write_fenced(wb, dst, u64::from(DST), &vec![0xEE; bytes])
            .unwrap();
        b.write_fenced(wb, sink, u64::from(SINK), &[0; 16]).unwrap();
        let mut m =
            Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
        let pages: Vec<RingPage> = (0..PAGES)
            .map(|k| RingPage {
                fill: Fill::Pushed,
                len: g.slot_bytes,
                out: vec![(0, g.slot_bytes, Dest::Tensix(dst, DST + k * g.slot_bytes))],
                signal: if k + 1 == PAGES {
                    Signal::Tensix(sink, SINK)
                } else {
                    Signal::None
                },
            })
            .collect();
        m.load_ring(
            a,
            wa,
            b,
            wb,
            Dir::AToB,
            Doorbell::Ready,
            Some((p, freed)),
            &pages,
        )
        .unwrap();
        let r = Ring::eth(producer, link(0).a, g, freed).unwrap();
        let mut list = Vec::new();
        let mut k = 0;
        for n in [2u32, 2, 4, 2, 2] {
            list.extend(r.send_batch(k, n, SRC + k * g.slot_bytes).unwrap());
            k += n;
        }
        assert_eq!(k, PAGES);
        r.check_send(&list).unwrap();
        let dram = a.dram_grid(wa).unwrap();
        let mut nc =
            DataMover::start_on(a, wa, p, &dram, DmMover::NC, tt_firmware_images::DM_NC.1).unwrap();
        nc.set_write_noc(a, wa, WriteNoc::Noc1).unwrap();
        nc.set_eth_writes(EthWrites::of(&[link(0).a]).unwrap())
            .unwrap();
        nc.run_list(a, wa, &list).unwrap();
        m.wait_ring(a, wa, b, wb, Dir::AToB, PAGES).unwrap();
        m.wait_word(b, wb, link(0).b, sink, u64::from(SINK), 1)
            .unwrap();
        assert!(read(b, wb, dst, u64::from(DST), bytes) == data);
        m.wait_word(a, wa, link(0).a, p, u64::from(freed), PAGES)
            .unwrap();
        a.tick(100_000);
        assert_eq!(a.read32(wa, p, u64::from(freed)).unwrap(), PAGES);
        nc.stop(a, wa).unwrap();
    });
}

/// The read probe (`ring::PROBE_DATA_ONLY` = 2, for `silicon_bench_eth_ring::
/// e1_read_rate`): pulled pages' slots free as their reads land, nothing is
/// sent, and the receiver sees no record.
#[test]
fn the_read_probe_reads_pages_and_sends_nothing() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        let g = RingGeometry {
            depth: 4,
            slot_bytes: 4096,
        };
        b.write_fenced(wb, dst, u64::from(DST), &vec![0xEE; 12 * 4096])
            .unwrap();
        let mut m =
            Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
        m.load_ring(
            a,
            wa,
            b,
            wb,
            Dir::AToB,
            Doorbell::Ready,
            None,
            &tensix_pages(12, 4096, src, dst, sink),
        )
        .unwrap();
        a.write32(wa, link(0).a.coord(), ring::PROBE_DATA_ONLY, 2)
            .unwrap();
        m.ring_ready(a, wa, Dir::AToB, 12).unwrap();
        m.wait_word(a, wa, link(0).a, link(0).a.coord(), ring::TX_SENT, 12)
            .unwrap();
        a.tick(200_000);
        let r = Mover::ring_state(b, wb, link(0).b).unwrap();
        assert_eq!((r.seen, r.done, r.error), (0, 0, 0));
        assert!(read(b, wb, dst, u64::from(DST), 12 * 4096)
            .iter()
            .all(|&v| v == 0xEE));
    });
}

/// `nc_write_rate`'s credit stream (`1795977504`: it never finished on silicon
/// with E1 live in ring mode and nothing loaded): one NC writing 16 KiB into
/// the TX slots and crediting the doorbell after every page, 240 pages, no
/// consumer. On ttsim it finishes, every credit counted.
#[test]
fn an_unconsumed_credit_stream_into_a_live_e1_finishes() {
    in_two_chips(|a, wa, b, wb| {
        let p = tensix(3, 4);
        let _m = Mover::start_ring(
            a,
            wa,
            b,
            wb,
            link(0),
            tt_firmware_images::ETH_E1,
            RingGeometry {
                depth: 8,
                slot_bytes: 16384,
            },
        )
        .unwrap();
        a.write_fenced(wa, p, u64::from(SRC), &pattern(16384, 0x298))
            .unwrap();
        let (x, y) = link(0).a.translated().unwrap();
        let (x, y) = (u32::from(x), u32::from(y));
        let mut list = Vec::new();
        for k in 0..240u32 {
            let to = ring::TX_SLOTS as u32 + (k % 2) * 16384;
            list.push([tt_isa::dm::op::WRITE_L1, x, y, to, SRC, 16384, 0, 0]);
            list.push([tt_isa::dm::op::CREDIT, x, y, ring::READY as u32, 1, 0, 0, 0]);
        }
        let dram = a.dram_grid(wa).unwrap();
        let mut nc =
            DataMover::start_on(a, wa, p, &dram, DmMover::NC, tt_firmware_images::DM_NC.1).unwrap();
        nc.set_write_noc(a, wa, WriteNoc::Noc1).unwrap();
        nc.set_eth_writes(EthWrites::of(&[link(0).a]).unwrap())
            .unwrap();
        nc.run_list(a, wa, &list).unwrap();
        assert_eq!(a.read32(wa, link(0).a.coord(), ring::READY).unwrap(), 240);
        nc.stop(a, wa).unwrap();
    });
}

/// Several producers on one ring (`Mover::load_ring_producers`): two NCs push
/// alternate batches of 2 pages, each crediting its own doorbell
/// (`ring::ready_word(p)`) once a batch and waiting on its own `freed` word,
/// which E1 credits for every producer. Twelve pages bit for bit, both freed
/// counts exact. Negative control: producer 1's credits withheld, the ring
/// stops at its first page (page 2) and producer 0's later batch waits behind
/// it, named by `RingStalled`.
#[test]
fn several_producers_push_one_ring_each_on_its_own_doorbell() {
    for withhold in [false, true] {
        in_two_chips(|a, wa, b, wb| {
            let (dst, sink) = (tensix(6, 7), tensix(2, 3));
            let tiles = [(3u8, 4u8), (4, 4)];
            let g = RingGeometry {
                depth: 8,
                slot_bytes: 4096,
            };
            const PAGES: u32 = 12;
            const BATCH: u32 = 2;
            let freed = tt_isa::dm::credit_word(5);
            let bytes = (PAGES * g.slot_bytes) as usize;
            let data = pattern(bytes, 0x2999);
            for &(x, y) in &tiles {
                a.write_fenced(wa, tensix(x, y), u64::from(SRC), &data)
                    .unwrap();
                a.write_fenced(wa, tensix(x, y), u64::from(freed), &[0; 16])
                    .unwrap();
            }
            b.write_fenced(wb, dst, u64::from(DST), &vec![0xEE; bytes])
                .unwrap();
            b.write_fenced(wb, sink, u64::from(SINK), &[0; 16]).unwrap();
            let mut m =
                Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
            let pages: Vec<RingPage> = (0..PAGES)
                .map(|k| RingPage {
                    fill: Fill::Pushed,
                    len: g.slot_bytes,
                    out: vec![(0, g.slot_bytes, Dest::Tensix(dst, DST + k * g.slot_bytes))],
                    signal: if k + 1 == PAGES {
                        Signal::Tensix(sink, SINK)
                    } else {
                        Signal::None
                    },
                })
                .collect();
            let producers: Vec<_> = tiles.iter().map(|&(x, y)| (tensix(x, y), freed)).collect();
            m.load_ring_producers(a, wa, b, wb, Dir::AToB, &producers, BATCH, &pages)
                .unwrap();
            let dram = a.dram_grid(wa).unwrap();
            let mut ncs = Vec::new();
            for (p, &(x, y)) in tiles.iter().enumerate() {
                let mut r = Ring::eth((x, y), link(0).a, g, freed).unwrap();
                r.received = ring::ready_word(p as u32) as u32;
                let mut list = Vec::new();
                for j in (0..PAGES / BATCH).filter(|j| *j as usize % tiles.len() == p) {
                    let first = j * BATCH;
                    let mut batch = r
                        .send_batch(first, BATCH, SRC + first * g.slot_bytes)
                        .unwrap();
                    if withhold && p == 1 {
                        batch.retain(|e| e[0] != tt_isa::dm::op::CREDIT);
                    }
                    list.extend(batch);
                }
                let mut nc = DataMover::start_on(
                    a,
                    wa,
                    tensix(x, y),
                    &dram,
                    DmMover::NC,
                    tt_firmware_images::DM_NC.1,
                )
                .unwrap();
                nc.set_write_noc(a, wa, WriteNoc::Noc1).unwrap();
                nc.set_eth_writes(EthWrites::of(&[link(0).a]).unwrap())
                    .unwrap();
                let n = nc.enqueue(a, wa, &list).unwrap();
                ncs.push((nc, n));
            }
            if withhold {
                match m.wait_ring(a, wa, b, wb, Dir::AToB, PAGES) {
                    Err(LinkError::RingStalled {
                        sender, receiver, ..
                    }) => {
                        assert_eq!((sender.sent, receiver.done), (2, 2), "stopped at page 2");
                    }
                    other => panic!("producer 1's credits withheld: {other:?}"),
                }
                let got = read(b, wb, dst, u64::from(DST), bytes);
                let two = 2 * g.slot_bytes as usize;
                assert!(got[..two] == data[..two]);
                assert!(got[two..].iter().all(|&v| v == 0xEE));
                return;
            }
            for (nc, n) in &mut ncs {
                nc.wait_for(a, wa, *n).unwrap();
            }
            m.wait_ring(a, wa, b, wb, Dir::AToB, PAGES).unwrap();
            m.wait_word(b, wb, link(0).b, sink, u64::from(SINK), 1)
                .unwrap();
            assert!(read(b, wb, dst, u64::from(DST), bytes) == data);
            for &(x, y) in &tiles {
                m.wait_word(a, wa, link(0).a, tensix(x, y), u64::from(freed), PAGES)
                    .unwrap();
            }
            for (nc, _) in ncs {
                nc.stop(a, wa).unwrap();
            }
        });
    }
}

/// A producer configuration half written while no list is loaded (`PRODUCERS`
/// 2, `BATCH` still 0, `TX_LEN` 0) is not read: E1 waits for the list. On
/// silicon E1 runs between the host's writes, and it read exactly this pair
/// mid-load and stopped with `RING` (`1795978440`); on ttsim E1 runs only when
/// ticked, so the gate stages the half-written state and ticks through it.
/// Then the whole load runs.
#[test]
fn a_half_written_producer_configuration_is_not_read() {
    in_two_chips(|a, wa, b, wb| {
        let (src, dst, sink) = (tensix(3, 4), tensix(6, 7), tensix(2, 3));
        let g = RingGeometry {
            depth: 4,
            slot_bytes: 4096,
        };
        let mut m =
            Mover::start_ring(a, wa, b, wb, link(0), tt_firmware_images::ETH_E1, g).unwrap();
        let c = link(0).a.coord();
        a.write32(wa, c, ring::PRODUCERS, 2).unwrap();
        a.write32(wa, c, ring::BATCH, 0).unwrap();
        a.tick(300_000);
        assert_eq!(Mover::ring_state(a, wa, link(0).a).unwrap().error, 0);
        let data = pattern(4 * 4096, 0x2911);
        a.write_fenced(wa, src, u64::from(SRC), &data).unwrap();
        b.write_fenced(wb, sink, u64::from(SINK), &[0; 16]).unwrap();
        m.load_ring(
            a,
            wa,
            b,
            wb,
            Dir::AToB,
            Doorbell::Ready,
            None,
            &tensix_pages(4, 4096, src, dst, sink),
        )
        .unwrap();
        m.ring_ready(a, wa, Dir::AToB, 4).unwrap();
        m.wait_ring(a, wa, b, wb, Dir::AToB, 4).unwrap();
        assert!(read(b, wb, dst, u64::from(DST), 4 * 4096) == data);
    });
}
