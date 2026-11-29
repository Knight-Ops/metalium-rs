//! Z1 of `docs/proposals/zero-copy.md` on silicon (cards 0 and 1): E1's ring
//! mode (`tt_isa::eth::mover::ring`), pages pipelined through `depth` slots
//! each way, against the store-and-forward mover (`silicon_bench_eth::
//! mover_breakdown`, run `1795967599`: Tensix -> Tensix at 44-45% of the link,
//! 1.56 us fixed; `silicon_bench_eth_hop`, 22 GB/s a byte).
//!
//! Staged, smallest first:
//!
//! ```text
//! cargo xtask silicon --release --device all --filter silicon_bench_eth_ring::ring_small
//! cargo xtask bench --release --device all --filter silicon_bench_eth_ring::ring_throughput
//! ```
//!
//! `ring_small` checks bit for bit (depth 2, 4 KiB slots, 8 pages, a list
//! reused for 200 runs). `ring_throughput` times a run of pages two ways: the
//! host (doorbell to the receiver's last write-out and the sender's last
//! acknowledgement), and the sending E1's own counter (the first page's pickup
//! to the last page's acknowledgement), Tensix L1 -> Tensix L1 at 4 / 16 / 64 /
//! 128 KiB and GDDR -> GDDR at 64 KiB / 2.25 MB (four 4-KiB tile slots a page in
//! four channels, the data-parallel lane's shape). Checked bit for bit.
//!
//! Prediction (Z1, before any run): a slope of 35-45 GB/s a byte (the stages
//! overlap; the wire is ~48), a 4-KiB page's fixed cost ~1.6-2.0 us doorbell to
//! acknowledgement, 2.25 MB in ~55-70 us. Kill: a slope under 30 GB/s at 64-128
//! KiB, or a 4-KiB page slower than today's 1.48-us hop.

#![cfg(feature = "silicon")]

use std::time::{Duration, Instant};

use tt_device::tlb::WindowKind;
use tt_isa::eth::mover::event as ev;
use tt_kernels::link::{
    Dest, Dir, Doorbell, EthEvent, Fill, Mover, RingGeometry, RingPage, Signal, Source,
};
use tt_tests::bench::{pattern, report, report_rate, wait_for_links, with_cards, Stats};
use tt_tests::harness::{tile, Dev};

/// E1's counter rate on these cards (`silicon_bench_eth_hop`, `1795960778`).
const E1_MHZ: f64 = 1350.0;
const RUNS: usize = 21;
/// Far above anything a session allocates: these cards hold no session.
const AT: u64 = 0x1000_0000;

fn pages_tensix(
    n: u32,
    page: u32,
    src: tt_isa::noc::NocCoord<tt_isa::noc::Noc0>,
    dst: tt_isa::noc::NocCoord<tt_isa::noc::Noc0>,
) -> Vec<RingPage> {
    (0..n)
        .map(|k| RingPage {
            fill: Fill::Pieces(vec![(Source::Tensix(src, 0x4_0000 + k * page), 0, page)]),
            len: page,
            out: vec![(0, page, Dest::Tensix(dst, 0x4_0000 + k * page))],
            signal: Signal::None,
        })
        .collect()
}

/// The sender's span, first pickup to the acknowledgement of `pages`, us.
fn sender_span(t: &[EthEvent], first: u32, pages: u32) -> Option<f64> {
    let pick = t
        .iter()
        .find(|e| e.event == ev::SEND_PICKUP && e.seq == first)?;
    let ack = t
        .iter()
        .find(|e| e.event == ev::ACK_SEEN && (e.seq.wrapping_sub(pages) as i32) >= 0)?;
    Some(f64::from(ack.cycles.wrapping_sub(pick.cycles)) / E1_MHZ)
}

struct Setup<'a> {
    a: &'a mut Dev<'static>,
    b: &'a mut Dev<'static>,
    wa: tt_device::Window,
    wb: tt_device::Window,
    link: tt_kernels::link::Link,
}

fn two_cards(f: impl FnOnce(&mut Setup<'_>)) {
    with_cards(|a, b| {
        let wa = a.alloc_window(WindowKind::TwoMib).unwrap();
        let wb = b.alloc_window(WindowKind::TwoMib).unwrap();
        let links = wait_for_links(a, &wa, b, &wb, 2, Duration::from_secs(10));
        let mut s = Setup {
            a,
            b,
            wa,
            wb,
            link: links[0],
        };
        f(&mut s);
        let l = s.link;
        tt_kernels::link::park_quiesced(s.a, &s.wa, l.a).unwrap();
        tt_kernels::link::park_quiesced(s.b, &s.wb, l.b).unwrap();
    });
}

/// Ring `n` more pages (from `done`), wait, and return host us and the
/// sender's counter span.
fn run(s: &mut Setup<'_>, m: &Mover, done: u32, n: u32) -> (f64, Option<f64>) {
    // The span on the sender's counter with no stamps (`ring::SPAN_*`): the
    // trace ring's ~7 L1 accesses a stamp, ~6 stamps a page, were in what
    // `1795976122` and `-350` measured.
    use tt_isa::eth::mover::ring;
    let c = s.link.a.coord();
    for (addr, v) in [
        (ring::SPAN_START, 0),
        (ring::SPAN_END, 0),
        (ring::SPAN_FROM, done + 1),
        (ring::SPAN_TO, done + n),
    ] {
        s.a.write32(&s.wa, c, addr, v).unwrap();
    }
    let _ = s.a.read32(&s.wa, c, ring::SPAN_TO).unwrap();
    let t0 = Instant::now();
    m.ring_ready(s.a, &s.wa, Dir::AToB, done + n).unwrap();
    m.wait_ring(s.a, &s.wa, s.b, &s.wb, Dir::AToB, done + n)
        .unwrap_or_else(|e| panic!("{e}"));
    let host = t0.elapsed().as_secs_f64() * 1e6;
    let (a, b) = (
        s.a.read32(&s.wa, c, ring::SPAN_START).unwrap(),
        s.a.read32(&s.wa, c, ring::SPAN_END).unwrap(),
    );
    let span = (a != 0 && b != 0).then(|| f64::from(b.wrapping_sub(a)) / E1_MHZ);
    (host, span)
}

#[test]
#[ignore = "benchmark"]
fn ring_small() {
    two_cards(|s| {
        let (src, dst) = (tile(s.a, 3, 4), tile(s.b, 3, 4));
        let g = RingGeometry {
            depth: 2,
            slot_bytes: 4096,
        };
        const N: u32 = 8;
        let bytes = (N * g.slot_bytes) as usize;
        let mut m = Mover::start_ring(
            s.a,
            &s.wa,
            s.b,
            &s.wb,
            s.link,
            tt_firmware_images::ETH_E1,
            g,
        )
        .unwrap();
        m.load_ring(
            s.a,
            &s.wa,
            s.b,
            &s.wb,
            Dir::AToB,
            Doorbell::Ready,
            None,
            &pages_tensix(N, g.slot_bytes, src, dst),
        )
        .unwrap();
        let mut us = Vec::new();
        for r in 0..200u32 {
            let data = pattern(bytes, 0x2930 + r);
            s.a.write_fenced(&s.wa, src, 0x4_0000, &data).unwrap();
            s.b.write_fenced(&s.wb, dst, 0x4_0000, &vec![0xEE; bytes])
                .unwrap();
            let t0 = Instant::now();
            m.ring_ready(s.a, &s.wa, Dir::AToB, (r + 1) * N).unwrap();
            m.wait_ring(s.a, &s.wa, s.b, &s.wb, Dir::AToB, (r + 1) * N)
                .unwrap_or_else(|e| panic!("run {r}: {e}"));
            us.push(t0.elapsed().as_secs_f64() * 1e6);
            let mut got = vec![0u8; bytes];
            s.b.read(&s.wb, dst, 0x4_0000, &mut got).unwrap();
            assert!(
                got == data,
                "run {r}: differs at byte {:?}",
                got.iter().zip(&data).position(|(x, y)| x != y)
            );
        }
        report(
            "Z1 ring, depth 2, 4 KiB slots, 8 pages Tensix -> Tensix, host doorbell to settled",
            "us",
            "host",
            Stats::of(us),
        );
    });
}

#[test]
#[ignore = "benchmark"]
fn ring_throughput() {
    two_cards(|s| {
        let (src, dst) = (tile(s.a, 3, 4), tile(s.b, 3, 4));
        // Tensix L1 -> Tensix L1: one run of pages a size.
        for (depth, slot, total) in [
            (1u32, 4096u32, 4096u32),
            (8, 16384, 16384),
            (8, 16384, 65536),
            (8, 16384, 131072),
            (8, 8192, 131072),
            (4, 16384, 131072),
        ] {
            let g = RingGeometry {
                depth,
                slot_bytes: slot,
            };
            let n = total / slot;
            let data = pattern(total as usize, total ^ depth);
            s.a.write_fenced(&s.wa, src, 0x4_0000, &data).unwrap();
            let mut m = Mover::start_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                s.link,
                tt_firmware_images::ETH_E1,
                g,
            )
            .unwrap();
            m.load_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                Dir::AToB,
                Doorbell::Ready,
                None,
                &pages_tensix(n, slot, src, dst),
            )
            .unwrap();
            let (mut host, mut e1) = (Vec::new(), Vec::new());
            for r in 0..RUNS as u32 {
                s.b.write_fenced(&s.wb, dst, 0x4_0000, &vec![0xEE; total as usize])
                    .unwrap();
                let (h, e) = run(s, &m, r * n, n);
                host.push(h);
                e1.extend(e);
                let mut got = vec![0u8; total as usize];
                s.b.read(&s.wb, dst, 0x4_0000, &mut got).unwrap();
                assert!(
                    got == data,
                    "{total} B, depth {depth}, slot {slot}, run {r}"
                );
            }
            let key = format!(
                "Z1 ring, Tensix -> Tensix, {} KiB in {n} pages of {} KiB, depth {depth}",
                total / 1024,
                slot / 1024
            );
            report(&format!("{key}, host"), "us", "host", Stats::of(host));
            report_rate(
                &format!("{key}, E1 pickup to last ack"),
                "E1 counter",
                f64::from(total),
                Stats::of(e1),
                None,
            );
        }
        // GDDR -> GDDR, four 4-KiB tile slots a page in four channels.
        let (ga, gb) = (s.a.dram_grid(&s.wa).unwrap(), s.b.dram_grid(&s.wb).unwrap());
        for pages in [4u32, 144] {
            let g = RingGeometry {
                depth: 8,
                slot_bytes: 16384,
            };
            let mut list = Vec::new();
            let mut want = Vec::new();
            for k in 0..pages {
                let (mut fill, mut out) = (Vec::new(), Vec::new());
                for i in 0..4u32 {
                    let at = AT + u64::from(k * 4 + i) * 4096;
                    let sr = ga
                        .channel(((k + i) % 8) as u8)
                        .unwrap()
                        .range(at, 4096)
                        .unwrap();
                    let dr = gb
                        .channel(((k * 3 + i) % 8) as u8)
                        .unwrap()
                        .range(at + 0x100_0000, 4096)
                        .unwrap();
                    let d = pattern(4096, k * 4 + i);
                    s.a.dram_write(&s.wa, sr, &d).unwrap();
                    fill.push((Source::Dram(sr), i * 4096, 4096));
                    out.push((i * 4096, 4096, Dest::Dram(dr)));
                    want.push((dr, d));
                }
                list.push(RingPage {
                    fill: Fill::Pieces(fill),
                    len: 16384,
                    out,
                    signal: Signal::None,
                });
            }
            let mut m = Mover::start_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                s.link,
                tt_firmware_images::ETH_E1,
                g,
            )
            .unwrap();
            m.load_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                Dir::AToB,
                Doorbell::Ready,
                None,
                &list,
            )
            .unwrap();
            let (mut host, mut e1) = (Vec::new(), Vec::new());
            for r in 0..RUNS as u32 {
                let (h, e) = run(s, &m, r * pages, pages);
                host.push(h);
                e1.extend(e);
            }
            for (i, (dr, d)) in want.iter().enumerate() {
                let mut got = vec![0u8; 4096];
                s.b.dram_read(&s.wb, *dr, &mut got).unwrap();
                assert!(&got == d, "GDDR {pages} pages: piece {i}");
            }
            let total = f64::from(pages * 16384);
            let key = format!(
                "Z1 ring, GDDR -> GDDR, {} KiB in {pages} pages of 4 tile slots, depth 8",
                pages * 16
            );
            report(&format!("{key}, host"), "us", "host", Stats::of(host));
            report_rate(
                &format!("{key}, E1 pickup to last ack"),
                "E1 counter",
                total,
                Stats::of(e1),
                None,
            );
        }
    });
}

/// The first event `e` at or past count `seq` (counts: records, landings,
/// completions and acknowledgements are stamped with a running count).
fn first_at(t: &[EthEvent], e: u32, seq: u32) -> Option<u32> {
    t.iter()
        .find(|x| x.event == e && (x.seq.wrapping_sub(seq) as i32) >= 0)
        .map(|x| x.cycles)
}

/// One metered run of `n` pages from `done`: both ends traced, each page's
/// stages printed on its end's own counter (us from that end's first stamp),
/// the meter's counters, and a summary. Returns the sender's span, us.
fn meter(s: &mut Setup<'_>, m: &Mover, done: u32, n: u32, label: &str) -> f64 {
    let l = s.link;
    m.set_trace(s.a, &s.wa, l.a, true).unwrap();
    m.set_trace(s.b, &s.wb, l.b, true).unwrap();
    let (s0, r0) = (
        Mover::ring_state(s.a, &s.wa, l.a).unwrap(),
        Mover::ring_state(s.b, &s.wb, l.b).unwrap(),
    );
    m.ring_ready(s.a, &s.wa, Dir::AToB, done + n).unwrap();
    m.wait_ring(s.a, &s.wa, s.b, &s.wb, Dir::AToB, done + n)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    let tx = m.take_trace(s.a, &s.wa, l.a).unwrap();
    let rx = m.take_trace(s.b, &s.wb, l.b).unwrap();
    m.set_trace(s.a, &s.wa, l.a, false).unwrap();
    m.set_trace(s.b, &s.wb, l.b, false).unwrap();
    let (s1, r1) = (
        Mover::ring_state(s.a, &s.wa, l.a).unwrap(),
        Mover::ring_state(s.b, &s.wb, l.b).unwrap(),
    );
    let us = |c: u32, base: u32| f64::from(c.wrapping_sub(base)) / E1_MHZ;
    let t0 = first_at(&tx, ev::SEND_PICKUP, done + 1).unwrap();
    let r0c = first_at(&rx, ev::RECORD_SEEN, done + 1).unwrap();
    println!(
        "MEASURE Z1 meter, {label}: page: sender pickup, reads done, data issued, record issued, ack seen | \
         receiver record seen, landed, written out, ack issued (us, each end's own counter)"
    );
    let f =
        |v: Option<u32>, base: u32| v.map_or("-".to_string(), |c| format!("{:.2}", us(c, base)));
    for k in 0..n {
        let q = done + k + 1;
        println!(
            "MEASURE   {k:3}: {} {} {} {} {} | {} {} {} {}",
            f(first_at(&tx, ev::SEND_PICKUP, q), t0),
            f(first_at(&tx, ev::NOC_IN_DONE, q), t0),
            f(first_at(&tx, ev::DATA_SENT, q), t0),
            f(first_at(&tx, ev::RECORD_SENT, q), t0),
            f(first_at(&tx, ev::ACK_SEEN, q), t0),
            f(first_at(&rx, ev::RECORD_SEEN, q), r0c),
            f(first_at(&rx, ev::LANDED, q), r0c),
            f(first_at(&rx, ev::NOC_OUT_DONE, q), r0c),
            f(first_at(&rx, ev::ACK_SENT, q), r0c),
        );
    }
    let last = done + n;
    let landed_first = first_at(&rx, ev::LANDED, done + 1).map(|c| us(c, r0c));
    let seen_last = first_at(&rx, ev::RECORD_SEEN, last).map(|c| us(c, r0c));
    println!(
        "MEASURE Z1 meter, {label}: receiver: landing stalls {} passes, first page landed at {landed_first:?} us, \
         last record seen at {seen_last:?} us (landed after the last record: no overlap of wire and write-out); \
         sender: queue busy {} passes",
        r1.land_stalls.wrapping_sub(r0.land_stalls),
        s1.queue_busy.wrapping_sub(s0.queue_busy),
    );
    sender_span(&tx, done + 1, last).unwrap()
}

/// The meter (Z1's silicon run `1795971955` was slow: ~19.5 GB/s, ~0.9 us a
/// page, the stages not overlapping). Per-page stamps at both ends, the
/// landing watermark's and the TX queue's stall counts, and the A/B of the
/// landing watermark against trusting the TX queue's order (a probe, checked
/// bit for bit every run; review H6).
#[test]
#[ignore = "benchmark"]
fn ring_meter() {
    two_cards(|s| {
        let (src, dst) = (tile(s.a, 3, 4), tile(s.b, 3, 4));
        for (depth, slot, total) in [(8u32, 16384u32, 131072u32), (8, 8192, 131072)] {
            let g = RingGeometry {
                depth,
                slot_bytes: slot,
            };
            let n = total / slot;
            let data = pattern(total as usize, total ^ depth ^ 0x77);
            s.a.write_fenced(&s.wa, src, 0x4_0000, &data).unwrap();
            let mut m = Mover::start_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                s.link,
                tt_firmware_images::ETH_E1,
                g,
            )
            .unwrap();
            m.load_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                Dir::AToB,
                Doorbell::Ready,
                None,
                &pages_tensix(n, slot, src, dst),
            )
            .unwrap();
            let mut done = 0;
            for wait in [true, false] {
                m.set_landing_wait(s.b, &s.wb, Dir::AToB, wait).unwrap();
                let label =
                    format!(
                    "Tensix -> Tensix, {} KiB in {n} pages of {} KiB, depth {depth}, landing {}",
                    total / 1024,
                    slot / 1024,
                    if wait { "watermark" } else { "trusting order (probe)" }
                );
                meter(s, &m, done, n, &label);
                done += n;
                let mut e1 = Vec::new();
                for _ in 0..RUNS {
                    s.b.write_fenced(&s.wb, dst, 0x4_0000, &vec![0xEE; total as usize])
                        .unwrap();
                    let (_, e) = run(s, &m, done, n);
                    done += n;
                    e1.extend(e);
                    let mut got = vec![0u8; total as usize];
                    s.b.read(&s.wb, dst, 0x4_0000, &mut got).unwrap();
                    assert!(got == data, "{label}: a run differs");
                }
                report_rate(
                    &format!("{label}, E1 pickup to last ack"),
                    "E1 counter",
                    f64::from(total),
                    Stats::of(e1),
                    None,
                );
            }
            m.set_landing_wait(s.b, &s.wb, Dir::AToB, true).unwrap();
        }
    });
}

/// Push mode (Z0 d's producer, the zero-copy design's mode): a Tensix NC on
/// card 0 writes each page into the sending E1's TX slot and credits its
/// doorbell (`channel::Ring::eth`: `WRITE_L1` at the tile's translated
/// coordinate on NoC #1, `CREDIT` of `ring::READY`, waiting on a `freed` word
/// E1 credits as slots come back); E1 reads nothing. Pages are sent from a
/// 512-KiB source cycled, into a 512-KiB destination cycled (so the last
/// lap is checked bit for bit). Timed on the sending E1's counter, first
/// pickup to the last acknowledgement, against the pull path
/// (`ring_throughput`, `ring_meter`).
#[test]
#[ignore = "benchmark"]
fn ring_push_throughput() {
    use tt_isa::dm::Mover as DmMover;
    use tt_kernels::channel::Ring;
    use tt_kernels::dm::{DataMover, EthWrites, WriteNoc};
    two_cards(|s| {
        let (p, dst) = (tile(s.a, 3, 4), tile(s.b, 3, 4));
        const SRC: u32 = 0x4_0000;
        const LAP: u32 = 512 << 10;
        let freed = tt_isa::dm::credit_word(5);
        let data = pattern(LAP as usize, 0x2977);
        s.a.write_fenced(&s.wa, p, u64::from(SRC), &data).unwrap();
        let dram = s.a.dram_grid(&s.wa).unwrap();
        let mut nc = DataMover::start_on(
            s.a,
            &s.wa,
            p,
            &dram,
            DmMover::NC,
            tt_firmware_images::DM_NC.1,
        )
        .unwrap();
        nc.set_write_noc(s.a, &s.wa, WriteNoc::Noc1).unwrap();
        nc.set_eth_writes(EthWrites::of(&[s.link.a]).unwrap())
            .unwrap();
        // `batch`: pages a producer credit (`Ring::send_batch`, stage 2); 1 is
        // a credit a page, each paying the T7 wait for its writes.
        for (depth, slot, pages, batch) in [
            (8u32, 16384u32, 8u32, 1u32),
            (8, 16384, 8, 4),
            (8, 16384, 32, 1),
            (8, 16384, 32, 4),
            (8, 8192, 64, 1),
            (16, 8192, 64, 8),
            (32, 4096, 64, 16),
            (4, 32768, 16, 1),
            (4, 32768, 16, 2),
            (8, 16384, 144, 1),
            (8, 16384, 144, 4),
        ] {
            let g = RingGeometry {
                depth,
                slot_bytes: slot,
            };
            // Pages a lap: the list's length, so page k is entry k % lap,
            // read from source slot k % lap and written to destination slot
            // k % lap.
            let per_lap = (LAP / slot).min(pages);
            s.a.write_fenced(&s.wa, p, u64::from(freed), &[0; 16])
                .unwrap();
            let mut m = Mover::start_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                s.link,
                tt_firmware_images::ETH_E1,
                g,
            )
            .unwrap();
            // One lap of pages, each written out to its place in the lap.
            let lap: Vec<RingPage> = (0..per_lap)
                .map(|k| RingPage {
                    fill: Fill::Pushed,
                    len: slot,
                    out: vec![(0, slot, Dest::Tensix(dst, 0x4_0000 + k * slot))],
                    signal: Signal::None,
                })
                .collect();
            m.load_ring(
                s.a,
                &s.wa,
                s.b,
                &s.wb,
                Dir::AToB,
                Doorbell::Ready,
                Some((p, freed)),
                &lap,
            )
            .unwrap();
            let r = Ring::eth((p.x(), p.y()), s.link.a, g, freed).unwrap();
            let (mut host, mut e1) = (Vec::new(), Vec::new());
            let mut done = 0u32;
            for run in 0..RUNS as u32 {
                s.b.write_fenced(
                    &s.wb,
                    dst,
                    0x4_0000,
                    &vec![0xEE; LAP.min(pages * slot) as usize],
                )
                .unwrap();
                let mut list = Vec::new();
                for k in (done..done + pages).step_by(batch as usize) {
                    list.extend(r.send_batch(k, batch, SRC + (k % per_lap) * slot).unwrap());
                }
                let c = s.link.a.coord();
                for (addr, v) in [
                    (tt_isa::eth::mover::ring::SPAN_START, 0),
                    (tt_isa::eth::mover::ring::SPAN_END, 0),
                    (tt_isa::eth::mover::ring::SPAN_FROM, done + 1),
                    (tt_isa::eth::mover::ring::SPAN_TO, done + pages),
                ] {
                    s.a.write32(&s.wa, c, addr, v).unwrap();
                }
                let _ =
                    s.a.read32(&s.wa, c, tt_isa::eth::mover::ring::SPAN_TO)
                        .unwrap();
                let t0 = Instant::now();
                let mut last = 0;
                for chunk in list.chunks(480) {
                    last = nc.enqueue(s.a, &s.wa, chunk).unwrap();
                }
                nc.wait_for(s.a, &s.wa, last).unwrap();
                m.wait_ring(s.a, &s.wa, s.b, &s.wb, Dir::AToB, done + pages)
                    .unwrap_or_else(|e| panic!("push, {pages} x {slot} B, run {run}: {e}"));
                host.push(t0.elapsed().as_secs_f64() * 1e6);
                let (a0, b0) = (
                    s.a.read32(&s.wa, c, tt_isa::eth::mover::ring::SPAN_START)
                        .unwrap(),
                    s.a.read32(&s.wa, c, tt_isa::eth::mover::ring::SPAN_END)
                        .unwrap(),
                );
                if a0 != 0 && b0 != 0 {
                    e1.push(f64::from(b0.wrapping_sub(a0)) / E1_MHZ);
                }
                done += pages;
                let n = (LAP.min(pages * slot)) as usize;
                let mut got = vec![0u8; n];
                s.b.read(&s.wb, dst, 0x4_0000, &mut got).unwrap();
                assert!(
                    got == data[..n],
                    "push, {pages} x {slot} B, run {run}: differs"
                );
            }
            let total = f64::from(pages * slot);
            let key = format!(
                "Z1 ring, pushed by a Tensix NC, {} KiB in {pages} pages of {} KiB, depth {depth}, {batch} a credit",
                pages * slot / 1024,
                slot / 1024
            );
            report(&format!("{key}, host"), "us", "host", Stats::of(host));
            report_rate(
                &format!("{key}, E1 pickup to last ack"),
                "E1 counter",
                total,
                Stats::of(e1),
                None,
            );
        }
        nc.stop(s.a, &s.wa).unwrap();
    });
}

/// The slot protocol alone (the kill's decisive check): E1 L1 -> E1 L1, no
/// Tensix at either end -- pages pushed with no producer (the TX slots
/// filled once by the host), the doorbell rung for the whole run at once,
/// nothing written out (each page left in its RX slot). What is left is
/// the wire, the record and the acknowledgement a page, and the loop:
/// against `mover_breakdown`'s staged -> landed at 95-99% of the link
/// (`1795967599`) and tt-metal's ~38 GB/s at 4 KiB packets (review §2.1).
#[test]
#[ignore = "benchmark"]
fn ring_l1_to_l1() {
    use tt_isa::eth::mover::ring;
    two_cards(|s| {
        for (depth, slot) in [
            (32u32, 4096u32),
            (16, 8192),
            (8, 16384),
            (4, 32768),
            (8, 4096),
            (8, 8192),
        ] {
            let g = RingGeometry {
                depth,
                slot_bytes: slot,
            };
            const PAGES: u32 = 64;
            for data_only in [false, true] {
                let mut m = Mover::start_ring(
                    s.a,
                    &s.wa,
                    s.b,
                    &s.wb,
                    s.link,
                    tt_firmware_images::ETH_E1,
                    g,
                )
                .unwrap();
                s.a.eth_write_fenced(
                    &s.wa,
                    s.link.a,
                    ring::TX_SLOTS,
                    &pattern((depth * slot) as usize, slot),
                )
                .unwrap();
                let lap: Vec<RingPage> = (0..depth)
                    .map(|_| RingPage {
                        fill: Fill::Pushed,
                        len: slot,
                        out: Vec::new(),
                        signal: Signal::None,
                    })
                    .collect();
                m.load_ring(
                    s.a,
                    &s.wa,
                    s.b,
                    &s.wb,
                    Dir::AToB,
                    Doorbell::Ready,
                    None,
                    &lap,
                )
                .unwrap();
                let c = s.link.a.coord();
                s.a.write32(&s.wa, c, ring::PROBE_DATA_ONLY, u32::from(data_only))
                    .unwrap();
                let (mut e1, mut busy) = (Vec::new(), Vec::new());
                let mut done = 0;
                for _ in 0..RUNS {
                    let b0 = Mover::ring_state(s.a, &s.wa, s.link.a).unwrap().queue_busy;
                    if data_only {
                        // No receiver in the loop: the span ends at the last
                        // data sent.
                        for (addr, v) in [
                            (ring::SPAN_START, 0),
                            (ring::SPAN_END, 0),
                            (ring::SPAN_FROM, done + 1),
                            (ring::SPAN_TO, done + PAGES),
                        ] {
                            s.a.write32(&s.wa, c, addr, v).unwrap();
                        }
                        let _ = s.a.read32(&s.wa, c, ring::SPAN_TO).unwrap();
                        m.ring_ready(s.a, &s.wa, Dir::AToB, done + PAGES).unwrap();
                        let t0 = Instant::now();
                        let end = loop {
                            let e = s.a.read32(&s.wa, c, ring::SPAN_END).unwrap();
                            if e != 0 {
                                break e;
                            }
                            assert!(t0.elapsed() < Duration::from_secs(2), "the probe stalled");
                        };
                        let start = s.a.read32(&s.wa, c, ring::SPAN_START).unwrap();
                        e1.push(f64::from(end.wrapping_sub(start)) / E1_MHZ);
                    } else {
                        let (_, e) = run(s, &m, done, PAGES);
                        e1.extend(e);
                    }
                    done += PAGES;
                    let b1 = Mover::ring_state(s.a, &s.wa, s.link.a).unwrap().queue_busy;
                    busy.push(f64::from(b1.wrapping_sub(b0)));
                }
                let key = format!(
                    "Z1 ring, E1 L1 -> E1 L1, {PAGES} pages of {} KiB, depth {depth}{}",
                    slot / 1024,
                    if data_only {
                        ", data only (probe: no records, no acks)"
                    } else {
                        ""
                    }
                );
                report_rate(
                    &format!("{key}, E1 span"),
                    "E1 counter",
                    f64::from(PAGES * slot),
                    Stats::of(e1),
                    None,
                );
                report(
                    &format!("{key}, sender passes with the queue busy"),
                    "passes",
                    "E1 count",
                    Stats::of(busy),
                );
                // The probe leaves the receiver behind: park both ends.
                tt_kernels::link::park_quiesced(s.a, &s.wa, s.link.a).unwrap();
                tt_kernels::link::park_quiesced(s.b, &s.wb, s.link.b).unwrap();
            }
        }
    });
}

/// The pull's reads alone (`ring::PROBE_DATA_ONLY` = 2: a page's slot is
/// free once its reads land, nothing is sent): E1's NoC #1 read rate with up
/// to `ring::READ_TXNS` pages in flight, 64 pages of 16 KiB, from one Tensix
/// tile's L1 (one 16-KiB read a page) and from GDDR (four 4-KiB reads a page
/// in four channels, through each channel's NoC #1 port). On the sender's
/// counter, the first pickup to the last page read.
#[test]
#[ignore = "benchmark"]
fn e1_read_rate() {
    use tt_isa::eth::mover::ring;
    two_cards(|s| {
        let src = tile(s.a, 3, 4);
        let ga = s.a.dram_grid(&s.wa).unwrap();
        const PAGES: u32 = 64;
        let g = RingGeometry {
            depth: 8,
            slot_bytes: 16384,
        };
        // Channels a page from GDDR: 0 is one Tensix tile's L1 instead; 8
        // bounds spreading a page wider (NoC #1 has one GDDR port a channel).
        for channels in [0u32, 4, 8] {
            let gddr = channels != 0;
            let lap: Vec<RingPage> = (0..8u32)
                .map(|k| RingPage {
                    fill: Fill::Pieces(if gddr {
                        let piece = 16384 / channels;
                        (0..channels)
                            .map(|i| {
                                let r = ga
                                    .channel(((k + i) % 8) as u8)
                                    .unwrap()
                                    .range(
                                        AT + u64::from(k * channels + i) * 4096,
                                        u64::from(piece),
                                    )
                                    .unwrap();
                                (Source::Dram(r), i * piece, piece)
                            })
                            .collect()
                    } else {
                        vec![(Source::Tensix(src, 0x4_0000 + k * 16384), 0, 16384)]
                    }),
                    len: 16384,
                    out: Vec::new(),
                    signal: Signal::None,
                })
                .collect();
            for pages in [1u32, PAGES] {
                let mut m = Mover::start_ring(
                    s.a,
                    &s.wa,
                    s.b,
                    &s.wb,
                    s.link,
                    tt_firmware_images::ETH_E1,
                    g,
                )
                .unwrap();
                m.load_ring(
                    s.a,
                    &s.wa,
                    s.b,
                    &s.wb,
                    Dir::AToB,
                    Doorbell::Ready,
                    None,
                    &lap,
                )
                .unwrap();
                let c = s.link.a.coord();
                s.a.write32(&s.wa, c, ring::PROBE_DATA_ONLY, 2).unwrap();
                let mut us = Vec::new();
                let mut done = 0;
                for _ in 0..RUNS {
                    for (addr, v) in [
                        (ring::SPAN_START, 0),
                        (ring::SPAN_END, 0),
                        (ring::SPAN_FROM, done + 1),
                        (ring::SPAN_TO, done + pages),
                    ] {
                        s.a.write32(&s.wa, c, addr, v).unwrap();
                    }
                    let _ = s.a.read32(&s.wa, c, ring::SPAN_TO).unwrap();
                    m.ring_ready(s.a, &s.wa, Dir::AToB, done + pages).unwrap();
                    let t0 = Instant::now();
                    let end = loop {
                        let e = s.a.read32(&s.wa, c, ring::SPAN_END).unwrap();
                        if e != 0 {
                            break e;
                        }
                        assert!(
                            t0.elapsed() < Duration::from_secs(2),
                            "the read probe stalled"
                        );
                    };
                    let start = s.a.read32(&s.wa, c, ring::SPAN_START).unwrap();
                    us.push(f64::from(end.wrapping_sub(start)) / E1_MHZ);
                    done += pages;
                }
                report_rate(
                    &format!(
                        "Z1 E1 NoC #1 reads alone, {pages} x 16 KiB from {}, up to {} pages in flight",
                        if gddr {
                            format!("GDDR ({channels} pieces a page in {channels} channels)")
                        } else {
                            "one Tensix L1".to_string()
                        },
                        ring::READ_TXNS
                    ),
                    "E1 counter",
                    f64::from(pages * 16384),
                    Stats::of(us),
                    None,
                );
                tt_kernels::link::park_quiesced(s.a, &s.wa, s.link.a).unwrap();
                tt_kernels::link::park_quiesced(s.b, &s.wb, s.link.b).unwrap();
            }
        }
    });
}

/// The push's writes alone: `producers` Tensix NCs on card 0 each write 256 x
/// 16 KiB (`WRITE_L1`, NoC #1) into its own part of one Ethernet tile's TX
/// slots, all at once, against the same NC writing another Tensix tile's L1;
/// and with a `CREDIT` of the ring's doorbell after every page (the T7 wait a
/// credit). Host-timed from the first enqueue to the last list's end (E1 is
/// parked: nothing reads the slots). Several producers is how the zero-copy
/// design pushes anyway: each producing unit its own output.
#[test]
#[ignore = "benchmark"]
fn nc_write_rate() {
    use tt_isa::dm::{op, Mover as DmMover};
    use tt_isa::eth::mover::ring;
    use tt_kernels::dm::{DataMover, EthWrites, L1Writes, WriteNoc};
    two_cards(|s| {
        // E1 live in ring mode with nothing loaded (it ignores its slots and
        // doorbell): `1795977270`'s list crediting a *parked* E1 after every
        // page never finished on silicon (ttsim finishes it: step297
        // `a_long_list_of_writes_and_credits_into_a_parked_e1_finishes`),
        // where every push bench crediting a running E1 passed.
        let _live = Mover::start_ring(
            s.a,
            &s.wa,
            s.b,
            &s.wb,
            s.link,
            tt_firmware_images::ETH_E1,
            RingGeometry {
                depth: 8,
                slot_bytes: 16384,
            },
        )
        .unwrap();
        let (ex, ey) = s.link.a.translated().unwrap();
        let dram = s.a.dram_grid(&s.wa).unwrap();
        let tiles = [(3u8, 4u8), (4, 4), (5, 4), (6, 4)];
        let peer = (7u8, 4u8);
        let mut ncs: Vec<DataMover<tt_isa::noc::Noc0>> = tiles
            .iter()
            .map(|&(x, y)| {
                let t = tile(s.a, x, y);
                s.a.write_fenced(&s.wa, t, 0x4_0000, &pattern(16384, u32::from(x)))
                    .unwrap();
                let mut nc = DataMover::start_on(
                    s.a,
                    &s.wa,
                    t,
                    &dram,
                    DmMover::NC,
                    tt_firmware_images::DM_NC.1,
                )
                .unwrap();
                nc.set_write_noc(s.a, &s.wa, WriteNoc::Noc1).unwrap();
                nc.set_eth_writes(EthWrites::of(&[s.link.a]).unwrap())
                    .unwrap();
                nc.set_l1_writes(L1Writes {
                    tiles: vec![peer],
                    window: 0x8_0000..0xA_0000,
                    ..Default::default()
                })
                .unwrap();
                nc
            })
            .collect();
        let _ = tile(s.a, peer.0, peer.1);
        // Pages a list: a gated list (and anything queued behind it) must fit
        // the mover's 512-entry ring, or the host's enqueue waits for room only
        // the gate's opening frees -- the deadlock `1795977270` and `-504` hit
        // on their first two-chunk list (a credit a page: 513 entries).
        let writes = |credit: bool| if credit { 200u32 } else { 256 };
        // (what, producers, into E1, credit a page)
        // The credit cases last: the one that failed before.
        for (what, producers, eth, credit) in [
            ("one NC into a Tensix L1 (baseline)", 1usize, false, false),
            ("one NC into E1's TX slots", 1, true, false),
            ("two NCs into one E1's TX slots", 2, true, false),
            ("four NCs into one E1's TX slots", 4, true, false),
            ("one NC into E1's TX slots, a CREDIT a page", 1, true, true),
            (
                "four NCs into one E1's TX slots, a CREDIT a page",
                4,
                true,
                true,
            ),
        ] {
            println!("MEASURE nc_write_rate: starting {what}");
            let gate = tt_isa::dm::credit_word(6);
            let lists: Vec<Vec<[u32; 8]>> = (0..producers)
                .map(|p| {
                    // Held at a start gate the host opens once every list is
                    // queued: an enqueue writes the list over the BAR (~0.36 ms
                    // a 480-entry list), longer than the writes timed.
                    let mut l = vec![[op::WAIT_CREDIT, gate, 0, 0, 0, 0, 0, 0]];
                    // Each producer its own 32 KiB of the slots, cycled.
                    let base = ring::TX_SLOTS as u32 + p as u32 * 0x8000;
                    for k in 0..writes(credit) {
                        let to = base + (k % 2) * 16384;
                        l.push(if eth {
                            [
                                op::WRITE_L1,
                                ex.into(),
                                ey.into(),
                                to,
                                0x4_0000,
                                16384,
                                0,
                                0,
                            ]
                        } else {
                            [
                                op::WRITE_L1,
                                peer.0.into(),
                                peer.1.into(),
                                0x8_0000 + (k % 2) * 16384,
                                0x4_0000,
                                16384,
                                0,
                                0,
                            ]
                        });
                        if credit {
                            l.push([
                                op::CREDIT,
                                ex.into(),
                                ey.into(),
                                ring::READY as u32,
                                1,
                                0,
                                0,
                                0,
                            ]);
                        }
                    }
                    l
                })
                .collect();
            let mut us = Vec::new();
            for &(x, y) in &tiles {
                let t = tile(s.a, x, y);
                s.a.write_fenced(&s.wa, t, u64::from(gate), &[0; 16])
                    .unwrap();
            }
            for run in 0..RUNS as u32 {
                let mut last = Vec::new();
                for (nc, l) in ncs.iter_mut().zip(&lists) {
                    let mut l = l.clone();
                    l[0][2] = run + 1;
                    assert!(
                        l.len() <= tt_isa::dm::LIST_MAX as usize,
                        "a gated list fits the ring"
                    );
                    // Held at the gate: an enqueue that would wait behind it is refused
                    // by name (`DmError::RingFull`) rather than deadlocked.
                    last.push(nc.enqueue_held(s.a, &s.wa, &l).unwrap());
                }
                let t0 = Instant::now();
                for &(x, y) in tiles.iter().take(producers) {
                    let t = tile(s.a, x, y);
                    s.a.write32(&s.wa, t, u64::from(gate), run + 1).unwrap();
                }
                for (nc, &n) in ncs.iter_mut().zip(&last) {
                    nc.release_held(n);
                }
                for (nc, n) in ncs.iter_mut().zip(last) {
                    nc.wait_for(s.a, &s.wa, n).unwrap();
                }
                us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            report_rate(
                &format!(
                    "Z1 push's writes alone: {what}, {producers} x {} x 16 KiB",
                    writes(credit)
                ),
                "host",
                f64::from(writes(credit) * 16384) * producers as f64,
                Stats::of(us),
                None,
            );
        }
        for nc in ncs {
            nc.stop(s.a, &s.wa).unwrap();
        }
    });
}

/// The credit stream that never finished on silicon (`1795977270` with E1
/// parked, `1795977504` with E1 live and nothing loaded; ttsim finishes both:
/// step297/step298 `..._finishes`), taken apart. One NC, one list of 160
/// pages, E1 live in ring mode and consuming nothing; each probe its own test
/// (one hang must not hide the others). On a timeout only the NC's own tile is
/// read (never the Ethernet tile, which may not answer): its last credit's
/// returned old value (`dm::CREDIT_RET`), i.e. how many credits completed.
fn credit_probe(what: &str, writes: bool, credit_tensix: bool, paced: bool) {
    use tt_isa::dm::{op, Mover as DmMover};
    use tt_isa::eth::mover::ring;
    use tt_kernels::dm::{DataMover, EthWrites, L1Writes, WriteNoc};
    two_cards(|s| {
        let _live = Mover::start_ring(
            s.a,
            &s.wa,
            s.b,
            &s.wb,
            s.link,
            tt_firmware_images::ETH_E1,
            RingGeometry {
                depth: 8,
                slot_bytes: 16384,
            },
        )
        .unwrap();
        let (ex, ey) = s.link.a.translated().unwrap();
        let (ex, ey) = (u32::from(ex), u32::from(ey));
        let p = tile(s.a, 3, 4);
        let word = tile(s.a, 4, 4);
        let dram = s.a.dram_grid(&s.wa).unwrap();
        s.a.write_fenced(&s.wa, p, 0x4_0000, &pattern(16384, 0x77))
            .unwrap();
        let (local, target) = (tt_isa::dm::credit_word(6), tt_isa::dm::credit_word(5));
        s.a.write_fenced(
            &s.wa,
            p,
            u64::from(local),
            &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )
        .unwrap();
        s.a.write_fenced(&s.wa, word, u64::from(target), &[0; 16])
            .unwrap();
        let mut nc = DataMover::start_on(
            s.a,
            &s.wa,
            p,
            &dram,
            DmMover::NC,
            tt_firmware_images::DM_NC.1,
        )
        .unwrap();
        nc.set_write_noc(s.a, &s.wa, WriteNoc::Noc1).unwrap();
        nc.set_eth_writes(EthWrites::of(&[s.link.a]).unwrap())
            .unwrap();
        nc.set_l1_writes(L1Writes {
            tiles: vec![(4, 4)],
            window: 0x8_0000..0xA_0000,
            ..Default::default()
        })
        .unwrap();
        let mut list = Vec::new();
        // 160 pages: a list fits the mover's 512 entries even paced (3 a
        // page); `b88c5e5`'s 200 paced did not (`Invalid(LENGTH)`).
        for k in 0..160u32 {
            if paced {
                // Met at once (the word holds 1): the push bench's per-page
                // wait on its `freed` word, without the waiting.
                list.push([op::WAIT_CREDIT, local, 1, 0, 0, 0, 0, 0]);
            }
            if writes {
                let to = ring::TX_SLOTS as u32 + (k % 2) * 16384;
                list.push([op::WRITE_L1, ex, ey, to, 0x4_0000, 16384, 0, 0]);
            }
            list.push(if credit_tensix {
                [op::CREDIT, 4, 4, target, 1, 0, 0, 0]
            } else {
                [op::CREDIT, ex, ey, ring::READY as u32, 1, 0, 0, 0]
            });
        }
        println!("MEASURE credit probe: starting {what}");
        let t0 = Instant::now();
        let n = nc.enqueue(s.a, &s.wa, &list).unwrap();
        match nc.wait_for(s.a, &s.wa, n) {
            Ok(()) => {
                println!(
                    "MEASURE credit probe: {what}: 160 pages in {:.1} us",
                    t0.elapsed().as_secs_f64() * 1e6
                );
                nc.stop(s.a, &s.wa).unwrap();
            }
            Err(e) => {
                let at = DmMover::NC.at(tt_isa::dm::CREDIT_RET) & !15;
                let mut ret = [0u8; 16];
                s.a.read(&s.wa, p, at, &mut ret).unwrap();
                let words: Vec<u32> = ret
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect();
                panic!(
                    "credit probe {what}: {e}; the NC's last credit returned {words:?} \
                     (the old value: the credits completed before the stall); \
                     reset both cards before more Ethernet use"
                );
            }
        }
    });
}

#[test]
#[ignore = "benchmark"]
fn credit_probe_credits_only() {
    credit_probe("credits only into a live idle E1", false, false, false);
}

#[test]
#[ignore = "benchmark"]
fn credit_probe_writes_then_tensix_credits() {
    credit_probe(
        "16-KiB writes into E1, each credit into a Tensix word",
        true,
        true,
        false,
    );
}

#[test]
#[ignore = "benchmark"]
fn credit_probe_writes_then_credits() {
    credit_probe(
        "16-KiB writes into E1, each credit into E1 (the failing pattern)",
        true,
        false,
        false,
    );
}

#[test]
#[ignore = "benchmark"]
fn credit_probe_writes_then_credits_paced() {
    credit_probe(
        "16-KiB writes into E1, each credit into E1, a met wait between pages",
        true,
        false,
        true,
    );
}

/// Several producers pushing (`Mover::load_ring_producers`), and striped over
/// both links: card 0's NCs push batches of 4 x 16 KiB pages (one credit a
/// batch, each producer its own doorbell and `freed` word) into one E1 (1, 2 or
/// 4 producers) or into both links' E1s (2 producers each), all released
/// together from a start gate (`DataMover::enqueue_held`). Timed by the host
/// from the gate's opening to every ring settled, and on each sending E1's
/// counter; the last lap's destination checked bit for bit. Against one NC's
/// ~21 GB/s and one E1's ~29-30 GB/s of writes in (`nc_write_rate`).
#[test]
#[ignore = "benchmark"]
fn ring_push_producers() {
    use tt_isa::dm::Mover as DmMover;
    use tt_isa::eth::mover::ring;
    use tt_kernels::channel::Ring;
    use tt_kernels::dm::{DataMover, EthWrites, WriteNoc};
    with_cards(|a, b| {
        let wa = a.alloc_window(WindowKind::TwoMib).unwrap();
        let wb = b.alloc_window(WindowKind::TwoMib).unwrap();
        let links = wait_for_links(a, &wa, b, &wb, 2, Duration::from_secs(10));
        const SRC: u32 = 0x4_0000;
        const PAGES: u32 = 144;
        const BATCH: u32 = 4;
        const LAP: u32 = 32;
        let g = RingGeometry {
            depth: 8,
            slot_bytes: 16384,
        };
        let freed = tt_isa::dm::credit_word(5);
        let gate = tt_isa::dm::credit_word(6);
        let tiles = [(3u8, 4u8), (4, 4), (5, 4), (6, 4)];
        let data = pattern(16384, 0x2900);
        let dram = a.dram_grid(&wa).unwrap();
        let dst = tile(b, 3, 4);
        // (what, links used, producers an E1)
        for (what, n_links, per_e1) in [
            ("one E1, 1 producer", 1usize, 1usize),
            ("one E1, 2 producers", 1, 2),
            ("one E1, 4 producers", 1, 4),
            ("both links' E1s, 2 producers each", 2, 2),
        ] {
            println!("MEASURE push producers: starting {what}");
            let mut movers = Vec::new();
            let mut ncs: Vec<(DataMover<tt_isa::noc::Noc0>, usize)> = Vec::new();
            let pages_a_link = PAGES / n_links as u32;
            for (li, link) in links.iter().take(n_links).enumerate() {
                let mut m = Mover::start_ring(a, &wa, b, &wb, *link, tt_firmware_images::ETH_E1, g)
                    .unwrap();
                let lap: Vec<RingPage> = (0..pages_a_link)
                    .map(|k| RingPage {
                        fill: Fill::Pushed,
                        len: g.slot_bytes,
                        out: vec![(
                            0,
                            g.slot_bytes,
                            Dest::Tensix(
                                dst,
                                0x4_0000 + (li as u32 * LAP + k % LAP) * g.slot_bytes,
                            ),
                        )],
                        signal: Signal::None,
                    })
                    .collect();
                let mine = &tiles[li * per_e1..(li + 1) * per_e1];
                for &(x, y) in mine {
                    let t = tile(a, x, y);
                    a.write_fenced(&wa, t, u64::from(SRC), &data).unwrap();
                    a.write_fenced(&wa, t, u64::from(freed), &[0; 16]).unwrap();
                    a.write_fenced(&wa, t, u64::from(gate), &[0; 16]).unwrap();
                }
                let producers: Vec<_> = mine.iter().map(|&(x, y)| (tile(a, x, y), freed)).collect();
                if per_e1 == 1 {
                    m.load_ring(
                        &mut *a,
                        &wa,
                        &mut *b,
                        &wb,
                        Dir::AToB,
                        Doorbell::Ready,
                        Some(producers[0]),
                        &lap,
                    )
                    .unwrap();
                } else {
                    m.load_ring_producers(
                        &mut *a,
                        &wa,
                        &mut *b,
                        &wb,
                        Dir::AToB,
                        &producers,
                        BATCH,
                        &lap,
                    )
                    .unwrap();
                }
                for (p, &(x, y)) in mine.iter().enumerate() {
                    let t = tile(a, x, y);
                    let mut nc = DataMover::start_on(
                        a,
                        &wa,
                        t,
                        &dram,
                        DmMover::NC,
                        tt_firmware_images::DM_NC.1,
                    )
                    .unwrap();
                    nc.set_write_noc(a, &wa, WriteNoc::Noc1).unwrap();
                    nc.set_eth_writes(EthWrites::of(&[link.a]).unwrap())
                        .unwrap();
                    ncs.push((nc, li * per_e1 + p));
                }
                movers.push(m);
            }
            let (mut host, mut spans) = (Vec::new(), Vec::new());
            for run in 0..RUNS as u32 {
                let done = run * pages_a_link;
                let mut held = Vec::new();
                for (nc, idx) in ncs.iter_mut() {
                    let li = *idx / per_e1;
                    let p = (*idx % per_e1) as u32;
                    let link = links[li];
                    let mut r = Ring::eth(tiles[*idx], link.a, g, freed).unwrap();
                    r.received = ring::ready_word(if per_e1 == 1 { 0 } else { p }) as u32;
                    let mut list =
                        vec![[tt_isa::dm::op::WAIT_CREDIT, gate, run + 1, 0, 0, 0, 0, 0]];
                    for j in 0..pages_a_link / BATCH {
                        if j as usize % per_e1 != p as usize {
                            continue;
                        }
                        // Pages count from the ring's start for the waits and
                        // slots; every page from the same 16 KiB source.
                        let first = done + j * BATCH;
                        let mut batch = r.send_batch(first, BATCH, SRC).unwrap();
                        for e in batch
                            .iter_mut()
                            .filter(|e| e[0] == tt_isa::dm::op::WRITE_L1)
                        {
                            e[4] = SRC;
                        }
                        list.extend(batch);
                    }
                    held.push(nc.enqueue_held(a, &wa, &list).unwrap());
                }
                let mut marks = Vec::new();
                for (li, link) in links.iter().take(n_links).enumerate() {
                    let c = link.a.coord();
                    for (addr, v) in [
                        (ring::SPAN_START, 0),
                        (ring::SPAN_END, 0),
                        (ring::SPAN_FROM, done + 1),
                        (ring::SPAN_TO, done + pages_a_link),
                    ] {
                        a.write32(&wa, c, addr, v).unwrap();
                    }
                    let _ = a.read32(&wa, c, ring::SPAN_TO).unwrap();
                    marks.push((li, c));
                }
                let t0 = Instant::now();
                for (k, (nc, idx)) in ncs.iter_mut().enumerate() {
                    let t = tile(a, tiles[*idx].0, tiles[*idx].1);
                    a.write32(&wa, t, u64::from(gate), run + 1).unwrap();
                    nc.release_held(held[k]);
                }
                for (li, m) in movers.iter().enumerate() {
                    if let Err(e) =
                        m.wait_ring(&mut *a, &wa, &mut *b, &wb, Dir::AToB, done + pages_a_link)
                    {
                        // Both ends' mailboxes: the code's name, the phase, every count.
                        let l = links[li];
                        let (sa, ra) = (Mover::state(a, &wa, l.a), Mover::ring_state(a, &wa, l.a));
                        let (sb, rb) = (Mover::state(b, &wb, l.b), Mover::ring_state(b, &wb, l.b));
                        panic!(
                            "{what}, run {run}, link {li}: {e}\n  sender {sa:?}\n  sender ring {ra:?}\n  \
                             receiver {sb:?}\n  receiver ring {rb:?}"
                        );
                    }
                }
                host.push(t0.elapsed().as_secs_f64() * 1e6);
                let mut worst = 0f64;
                for (_, c) in marks {
                    let (s0, s1) = (
                        a.read32(&wa, c, ring::SPAN_START).unwrap(),
                        a.read32(&wa, c, ring::SPAN_END).unwrap(),
                    );
                    if s0 != 0 && s1 != 0 {
                        worst = worst.max(f64::from(s1.wrapping_sub(s0)) / E1_MHZ);
                    }
                }
                spans.push(worst);
                for (nc, n) in ncs.iter_mut().zip(held) {
                    nc.0.wait_for(a, &wa, n).unwrap();
                }
            }
            let mut got = vec![0u8; 16384];
            for k in 0..(LAP * n_links as u32) {
                b.read(&wb, dst, 0x4_0000 + u64::from(k) * 16384, &mut got)
                    .unwrap();
                assert!(got == data, "{what}: destination slot {k}");
            }
            let total = f64::from(PAGES * 16384);
            let key = format!(
                "Z1 push, {} KiB in 16-KiB pages, {BATCH} a credit, {what}",
                PAGES * 16
            );
            report_rate(
                &format!("{key}, host from the gate"),
                "host",
                total,
                Stats::of(host),
                None,
            );
            report_rate(
                &format!("{key}, slowest E1's span"),
                "E1 counter",
                total,
                Stats::of(spans),
                None,
            );
            for (nc, _) in ncs {
                nc.stop(a, &wa).unwrap();
            }
            for l in links.iter().take(n_links) {
                tt_kernels::link::park_quiesced(a, &wa, l.a).unwrap();
                tt_kernels::link::park_quiesced(b, &wb, l.b).unwrap();
            }
        }
    });
}
