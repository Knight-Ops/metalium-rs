//! F2 (`docs/guide/multi-card.md`): one Ethernet hop between the
//! two cards with the E1 movers' queue mode, no host in the loop, and a
//! two-card exchange -- the go/no-go for tensor parallelism's latency use
//! (kill: an exchange above 15 us at 4-16 KiB).
//!
//! `cargo xtask bench --filter silicon_bench_eth_hop` (cards 0 and 1)
//!
//! Every figure is host-timed over a chain of `ROUND_TRIPS` transfers that
//! the E1s drive themselves after one host ring, so the host's PCIe polling
//! is paid once a chain, not once a transfer; a hop is half a round trip. The
//! one-link ping-pong is also timed by card 0's E1 counter (the span between
//! consecutive pickups). Each chain is checked bit for bit after it runs.
//! ttsim checks the same chains' data, not their time (`step290_eth_queue`).
//!
//! * `ping_pong_one_link`: card 0 -> card 1 -> card 0 over one link, each E1
//!   ringing its own doorbell on arrival (`Signal::PartnerReady`); each E1
//!   both sends and receives.
//! * `ping_pong_two_links`: out on one link, back on the other, each arrival
//!   ringing the other link's sender through a Tensix credit word: each E1 only sends or
//!   only receives.
//! * `exchange`: both cards send their half at once, each on its own link,
//!   rung through a Tensix credit word E1 reads over the NoC and signalled
//!   into the other card's Tensix credit word, which is the next round's
//!   doorbell: a chain of all-gathers of two halves, each round starting when
//!   the previous round's other half has arrived. A split decode step's
//!   gather is this plus a mover's `CREDIT` and `WAIT_CREDIT` and a barrier.
//! * `gddr_hop`: the one-link ping-pong GDDR to GDDR.
//! * `ping_pong_pieces`: the one-link ping-pong of strided 32- and 64-byte
//!   pieces against one transfer of their bytes: E1's small-request rate,
//!   which the row form of a decode row's gather waits for.

#![cfg(feature = "silicon")]

use std::time::Instant;

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::eth::mover::{self, event as ev};
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::link::{Dest, Dir, Doorbell, Link, LinkError, Mover, Signal, Source, Transfer};
use tt_tests::bench::{report, with_cards, Conditions, Stats};
use tt_tests::data::pattern;
use tt_tests::harness::{tile, Dev};

const SIZES: [u32; 4] = [4 << 10, 8 << 10, 16 << 10, 64 << 10];
/// Transfers each way in one timed chain.
const ROUND_TRIPS: u32 = 1000;
/// Timed chains a size, after one warm-up chain.
const CHAINS: usize = 7;
/// Round trips in the E1-counter-timed chain (the trace ring holds 1,024
/// events, nine a round trip at card 0's end).
const TRACED: u32 = 100;
/// The kill line for an exchange: above it, tensor parallelism gains nothing.
const KILL_US: f64 = 15.0;

const CREDIT: u32 = tt_isa::dm::CREDITS as u32;
const SRC: u32 = 0x8_0000;
const DST: u32 = 0x10_0000;

struct Pair<'a> {
    a: &'a mut Dev<'static>,
    b: &'a mut Dev<'static>,
    wa: Window,
    wb: Window,
    links: Vec<Link>,
    ta: NocCoord<Noc0>,
    tb: NocCoord<Noc0>,
}

fn pair(f: impl FnOnce(&mut Pair<'_>)) {
    with_cards(|a, b| {
        Conditions::measure(a, 0, tt_tests::harness::tensix_tile()).print();
        let wa = a.alloc_window(WindowKind::TwoMib).unwrap();
        let wb = b.alloc_window(WindowKind::TwoMib).unwrap();
        let links =
            tt_tests::bench::wait_for_links(a, &wa, b, &wb, 2, std::time::Duration::from_secs(10));
        println!("MEASURE {} links between the cards", links.len());
        let (ta, tb) = (tile(a, 3, 4), tile(b, 4, 4));
        let mut p = Pair {
            a,
            b,
            wa,
            wb,
            links,
            ta,
            tb,
        };
        f(&mut p);
    });
}

impl Pair<'_> {
    fn start(&mut self, l: Link) -> Mover {
        Mover::start(
            (self.a, &self.wa),
            (self.b, &self.wb),
            l,
            tt_firmware_images::ETH_E1,
        )
        .unwrap()
    }

    fn park(&mut self, l: Link) {
        tt_kernels::link::park_quiesced(self.a, &self.wa, l.a).unwrap();
        tt_kernels::link::park_quiesced(self.b, &self.wb, l.b).unwrap();
    }

    /// Both cards' credit words (and the rest of their 16-byte units) to
    /// `v`, fenced: only while no E1 can add to them.
    fn set_credit(&mut self, v: u32) {
        let mut unit = [0u8; 16];
        unit[..4].copy_from_slice(&v.to_le_bytes());
        self.a
            .write_fenced(&self.wa, self.ta, u64::from(CREDIT), &unit)
            .unwrap();
        self.b
            .write_fenced(&self.wb, self.tb, u64::from(CREDIT), &unit)
            .unwrap();
    }
}

/// A wait that failed: every end of `links` read twice, 20 ms apart (a
/// heartbeat that moved is an end still running its loop), with both cards'
/// credit words; then every E1 of `links` parked, so the child leaves no
/// mover running; then the panic. Added after run `1795960810`'s `exchange` stalled with
/// only one end's `ERROR` checked; it named run `1795962449`'s cause.
fn stalled(p: &mut Pair<'_>, links: &[Link], what: &str, e: LinkError) -> ! {
    for sample in 0..2 {
        for l in links {
            let a = (Mover::state(p.a, &p.wa, l.a), Mover::niu(p.a, &p.wa, l.a));
            let b = (Mover::state(p.b, &p.wb, l.b), Mover::niu(p.b, &p.wb, l.b));
            println!(
                "MEASURE stall {what}, sample {sample}, link X {} <-> X {}: card 0 end {a:?}",
                l.a.x(),
                l.b.x()
            );
            println!(
                "MEASURE stall {what}, sample {sample}, link X {} <-> X {}: card 1 end {b:?}",
                l.a.x(),
                l.b.x()
            );
        }
        let ca = p.a.read32(&p.wa, p.ta, u64::from(CREDIT));
        let cb = p.b.read32(&p.wb, p.tb, u64::from(CREDIT));
        println!(
            "MEASURE stall {what}, sample {sample}: credit words card 0 {ca:?}, card 1 {cb:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    for l in links {
        p.park(*l);
    }
    panic!("{what}: {e}");
}

/// Run chains of round trips on a started pair of queues whose card-0 end is
/// rung by `READY` at `at` and bounded by `LIMIT` at `ends` (both senders):
/// the host raises both limits by `ROUND_TRIPS`, rings card 0 once if it has
/// not run, and waits for card 0's doorbell to have counted every return.
/// Returns microseconds a round trip, a chain each.
fn chains(
    p: &mut Pair<'_>,
    m: &Mover,
    a_end: (Dir, Link),
    b_end: (Dir, Link),
    bell: (NocCoord<Noc0>, u64),
) -> Vec<f64> {
    let mut us = Vec::new();
    let mut done = 0u32;
    for chain in 0..=CHAINS {
        let to = done + ROUND_TRIPS;
        m.set_queue_limit(p.b, &p.wb, b_end.0, to).unwrap();
        let _ = p.b.read32(&p.wb, b_end.1.b.coord(), mover::queue::LIMIT);
        let t0 = Instant::now();
        m.set_queue_limit(p.a, &p.wa, a_end.0, to).unwrap();
        if chain == 0 {
            m.ring(p.a, &p.wa, a_end.0, 1).unwrap();
        }
        // Card 0's doorbell: its ring plus one a return.
        if let Err(e) = m.wait_word(p.a, &p.wa, a_end.1.a, bell.0, bell.1, to + 1) {
            let links = if a_end.1 == b_end.1 {
                vec![a_end.1]
            } else {
                vec![a_end.1, b_end.1]
            };
            stalled(p, &links, "a ping-pong chain", e);
        }
        let t = t0.elapsed();
        if chain > 0 {
            us.push(t.as_secs_f64() * 1e6 / f64::from(ROUND_TRIPS));
        }
        done = to;
    }
    us
}

fn check(p: &mut Pair<'_>, len: u32, data: &[u8], what: &str) {
    let mut got = vec![0u8; len as usize];
    p.a.read(&p.wa, p.ta, u64::from(DST), &mut got).unwrap();
    assert!(got == data, "{what}: the round trip is not the identity");
}

fn hop_report(key: &str, len: u32, rtt_us: Vec<f64>) -> f64 {
    let hop = Stats::of(rtt_us.iter().map(|v| v / 2.0));
    let median = hop.median;
    report(
        &format!("{key} {} KiB, a hop (half a round trip)", len >> 10),
        "us",
        "host",
        hop,
    );
    median
}

#[test]
#[ignore = "benchmark"]
fn ping_pong_one_link() {
    pair(|p| {
        let l = p.links[0];
        for len in SIZES {
            let data = pattern(len as usize, len);
            p.a.write(&p.wa, p.ta, u64::from(SRC), &data).unwrap();
            p.a.write_fenced(&p.wa, p.ta, u64::from(DST), &vec![0xEE; len as usize])
                .unwrap();
            let mut m = p.start(l);
            let (ta, tb) = (p.ta, p.tb);
            m.load_queue(
                p.b,
                &p.wb,
                Dir::BToA,
                Doorbell::Ready,
                &[Transfer {
                    src: Source::Tensix(tb, DST),
                    dst: Dest::Tensix(ta, DST),
                    len,
                    signal: Signal::PartnerReady,
                }],
                1,
            )
            .unwrap();
            m.load_queue(
                p.a,
                &p.wa,
                Dir::AToB,
                Doorbell::Ready,
                &[Transfer {
                    src: Source::Tensix(ta, SRC),
                    dst: Dest::Tensix(tb, DST),
                    len,
                    signal: Signal::PartnerReady,
                }],
                1,
            )
            .unwrap();
            let rtt = chains(
                p,
                &m,
                (Dir::AToB, l),
                (Dir::BToA, l),
                (l.a.coord(), mover::queue::READY),
            );
            check(p, len, &data, "one link");
            hop_report("F2 hop, one link, Tensix -> Tensix", len, rtt);
            report(
                &format!(
                    "F2 hop, one link, Tensix -> Tensix {} KiB, a hop",
                    len >> 10
                ),
                "us",
                "E1 counter",
                traced_hops(p, &m, l),
            );
            p.park(l);
        }
    });
}

/// Round trips on an idle one-link ping-pong (both queues at their limit,
/// `Dir::AToB` from card 0), timed by card 0's E1 counter: two single round
/// trips 50 ms apart give the counter's rate against the host (the
/// `silicon_bench_eth` method), then `TRACED` back to back give the span
/// between consecutive pickups, a round trip; halved, a hop.
fn traced_hops(p: &mut Pair<'_>, m: &Mover, l: Link) -> Stats {
    let issued = m.queue_issued(p.a, &p.wa, Dir::AToB).unwrap();
    m.set_trace(p.a, &p.wa, l.a, true).unwrap();
    let run = |p: &mut Pair<'_>, to: u32| -> Instant {
        m.set_queue_limit(p.b, &p.wb, Dir::BToA, to).unwrap();
        let _ = p.b.read32(&p.wb, l.b.coord(), mover::queue::LIMIT).unwrap();
        m.set_queue_limit(p.a, &p.wa, Dir::AToB, to).unwrap();
        let h = Instant::now();
        if let Err(e) = m.wait_word(p.a, &p.wa, l.a, l.a.coord(), mover::queue::READY, to + 1) {
            stalled(p, &[l], "the E1-counter chain", e);
        }
        h
    };
    let h0 = run(p, issued + 1);
    std::thread::sleep(std::time::Duration::from_millis(50));
    let h1 = run(p, issued + 2);
    run(p, issued + 2 + TRACED);
    let t = m.take_trace(p.a, &p.wa, l.a).unwrap();
    m.set_trace(p.a, &p.wa, l.a, false).unwrap();
    let picks: Vec<u32> = t
        .iter()
        .filter(|e| e.event == ev::SEND_PICKUP)
        .map(|e| e.cycles)
        .collect();
    assert_eq!(picks.len(), TRACED as usize + 2, "every pickup traced");
    let mhz = f64::from(picks[1].wrapping_sub(picks[0])) / ((h1 - h0).as_secs_f64() * 1e6);
    println!("MEASURE E1 counter {mhz:.1} MHz");
    Stats::of(
        picks[2..]
            .windows(2)
            .map(|w| f64::from(w[1].wrapping_sub(w[0])) / mhz / 2.0),
    )
}

#[test]
#[ignore = "benchmark"]
fn ping_pong_two_links() {
    pair(|p| {
        assert!(p.links.len() >= 2, "both links up");
        let (out, home) = (p.links[0], p.links[1]);
        for len in SIZES {
            let data = pattern(len as usize, len ^ 7);
            p.a.write(&p.wa, p.ta, u64::from(SRC), &data).unwrap();
            p.a.write_fenced(&p.wa, p.ta, u64::from(DST), &vec![0xEE; len as usize])
                .unwrap();
            let (ta, tb) = (p.ta, p.tb);
            // Each link's sender rung by a Tensix credit word the other link
            // adds to (E1 on NoC #1: `Signal::Ethernet` is NoC #0 only): card
            // 0's set to 1, card 1's to 0, fenced, before either queue loads.
            p.a.write_fenced(
                &p.wa,
                ta,
                u64::from(CREDIT),
                &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            )
            .unwrap();
            p.b.write_fenced(&p.wb, tb, u64::from(CREDIT), &[0; 16])
                .unwrap();
            let mut mo = p.start(out);
            let mut mh = p.start(home);
            mh.load_queue(
                p.b,
                &p.wb,
                Dir::BToA,
                Doorbell::Tensix(tb, CREDIT),
                &[Transfer {
                    src: Source::Tensix(tb, DST),
                    dst: Dest::Tensix(ta, DST),
                    len,
                    signal: Signal::Tensix(ta, CREDIT),
                }],
                1,
            )
            .unwrap();
            mo.load_queue(
                p.a,
                &p.wa,
                Dir::AToB,
                Doorbell::Tensix(ta, CREDIT),
                &[Transfer {
                    src: Source::Tensix(ta, SRC),
                    dst: Dest::Tensix(tb, DST),
                    len,
                    signal: Signal::Tensix(tb, CREDIT),
                }],
                1,
            )
            .unwrap();
            // Card 0 sent its first as its queue loaded; every later one is
            // rung by the return. The host waits on card 0's receiver's own
            // count, never on a word an E1 adds to.
            let mut us = Vec::new();
            let mut done = 0u32;
            for chain in 0..=CHAINS {
                let to = done + ROUND_TRIPS;
                mh.set_queue_limit(p.b, &p.wb, Dir::BToA, to).unwrap();
                let _ = p.b.read32(&p.wb, home.b.coord(), mover::queue::LIMIT);
                let t0 = Instant::now();
                mo.set_queue_limit(p.a, &p.wa, Dir::AToB, to).unwrap();
                if let Err(e) = mo.wait_word(
                    p.a,
                    &p.wa,
                    home.a,
                    home.a.coord(),
                    mover::queue::SIGNALLED,
                    to,
                ) {
                    stalled(p, &[out, home], &format!("two links {} KiB", len >> 10), e);
                }
                if chain > 0 {
                    us.push(t0.elapsed().as_secs_f64() * 1e6 / f64::from(ROUND_TRIPS));
                }
                done = to;
            }
            check(p, len, &data, "two links");
            hop_report("F2 hop, two links, Tensix -> Tensix", len, us);
            p.park(out);
            p.park(home);
        }
    });
}

#[test]
#[ignore = "benchmark"]
fn exchange() {
    pair(|p| {
        assert!(p.links.len() >= 2, "both links up");
        let (out, home) = (p.links[0], p.links[1]);
        let mut verdict = Vec::new();
        for len in SIZES {
            let (ta, tb) = (p.ta, p.tb);
            // Each card's tensor at `DST`: half 0 (card 0's) then half 1.
            let (h0, h1) = (
                pattern(len as usize, len + 1),
                pattern(len as usize, len + 2),
            );
            p.a.write(&p.wa, ta, u64::from(DST), &h0).unwrap();
            p.a.write_fenced(&p.wa, ta, u64::from(DST + len), &vec![0xEE; len as usize])
                .unwrap();
            p.b.write(&p.wb, tb, u64::from(DST), &vec![0xEE; len as usize])
                .unwrap();
            p.b.write_fenced(&p.wb, tb, u64::from(DST + len), &h1)
                .unwrap();
            // Each card's arrival word is its own next round's doorbell, so
            // both start one ahead -- round 1 is rung on both cards -- and are
            // set, fenced, before either queue is loaded. Never written by the
            // host after: a posted write landing after the other card's first
            // arrival overwrites that addition, and the chain stops one short
            // (run `1795962449`: card 1's word 1,000 of 1,001).
            p.set_credit(1);
            let mut mo = p.start(out);
            let mut mh = p.start(home);
            mo.load_queue(
                p.a,
                &p.wa,
                Dir::AToB,
                Doorbell::Tensix(ta, CREDIT),
                &[Transfer {
                    src: Source::Tensix(ta, DST),
                    dst: Dest::Tensix(tb, DST),
                    len,
                    signal: Signal::Tensix(tb, CREDIT),
                }],
                1,
            )
            .unwrap();
            mh.load_queue(
                p.b,
                &p.wb,
                Dir::BToA,
                Doorbell::Tensix(tb, CREDIT),
                &[Transfer {
                    src: Source::Tensix(tb, DST + len),
                    dst: Dest::Tensix(ta, DST + len),
                    len,
                    signal: Signal::Tensix(ta, CREDIT),
                }],
                1,
            )
            .unwrap();
            // Round 1 went as each queue loaded; every later round is rung
            // by the other card's arrival.
            let mut us = Vec::new();
            let mut done = 0u32;
            for chain in 0..=CHAINS {
                let to = done + ROUND_TRIPS;
                mh.set_queue_limit(p.b, &p.wb, Dir::BToA, to).unwrap();
                let t0 = Instant::now();
                mo.set_queue_limit(p.a, &p.wa, Dir::AToB, to).unwrap();
                if let Err(e) = mo.wait_word(p.a, &p.wa, home.a, ta, u64::from(CREDIT), to + 1) {
                    stalled(
                        p,
                        &[out, home],
                        &format!("exchange {} KiB, card 0", len >> 10),
                        e,
                    );
                }
                if let Err(e) = mh.wait_word(p.b, &p.wb, out.b, tb, u64::from(CREDIT), to + 1) {
                    stalled(
                        p,
                        &[out, home],
                        &format!("exchange {} KiB, card 1", len >> 10),
                        e,
                    );
                }
                if chain > 0 {
                    us.push(t0.elapsed().as_secs_f64() * 1e6 / f64::from(ROUND_TRIPS));
                }
                done = to;
            }
            let whole: Vec<u8> = h0.iter().chain(&h1).copied().collect();
            for (d, w, t, card) in [(&mut *p.a, &p.wa, ta, 0), (&mut *p.b, &p.wb, tb, 1)] {
                let mut got = vec![0u8; 2 * len as usize];
                d.read(w, t, u64::from(DST), &mut got).unwrap();
                assert!(got == whole, "card {card} does not hold both halves");
            }
            let s = Stats::of(us);
            let median = s.median;
            report(
                &format!(
                    "F2 exchange, two cards, two links, {} KiB a half, a round",
                    len >> 10
                ),
                "us",
                "host",
                s,
            );
            verdict.push((len, median));
            p.park(out);
            p.park(home);
        }
        for (len, us) in verdict {
            println!(
                "MEASURE F2 verdict {} KiB: {us:.2} us a round, kill line {KILL_US} us: {}",
                len >> 10,
                if us > KILL_US { "KILLED" } else { "under" }
            );
        }
    });
}

#[test]
#[ignore = "benchmark"]
fn gddr_hop() {
    pair(|p| {
        let l = p.links[0];
        let (ga, gb) = (p.a.dram_grid(&p.wa).unwrap(), p.b.dram_grid(&p.wb).unwrap());
        let (ca, cb) = (ga.channels().next().unwrap(), gb.channels().last().unwrap());
        // Far above anything a session has allocated: these cards hold no session.
        const AT: u64 = 0x1000_0000;
        for len in [4u32 << 10, 16 << 10] {
            let src = ca.range(AT, u64::from(len)).unwrap();
            let mid = cb.range(AT, u64::from(len)).unwrap();
            let back = ca.range(AT + 0x10_0000, u64::from(len)).unwrap();
            let data = pattern(len as usize, len ^ 0x55);
            p.a.dram_write(&p.wa, src, &data).unwrap();
            p.a.dram_write(&p.wa, back, &vec![0xEE; len as usize])
                .unwrap();
            let mut m = p.start(l);
            m.load_queue(
                p.b,
                &p.wb,
                Dir::BToA,
                Doorbell::Ready,
                &[Transfer {
                    src: Source::Dram(mid),
                    dst: Dest::Dram(back),
                    len,
                    signal: Signal::PartnerReady,
                }],
                1,
            )
            .unwrap();
            m.load_queue(
                p.a,
                &p.wa,
                Dir::AToB,
                Doorbell::Ready,
                &[Transfer {
                    src: Source::Dram(src),
                    dst: Dest::Dram(mid),
                    len,
                    signal: Signal::PartnerReady,
                }],
                1,
            )
            .unwrap();
            let rtt = chains(
                p,
                &m,
                (Dir::AToB, l),
                (Dir::BToA, l),
                (l.a.coord(), mover::queue::READY),
            );
            let mut got = vec![0u8; len as usize];
            p.a.dram_read(&p.wa, back, &mut got).unwrap();
            assert!(got == data, "GDDR round trip");
            hop_report("F2 hop, one link, GDDR -> GDDR", len, rtt);
            p.park(l);
        }
    });
}

/// Striping one direction over both links: a round trip of `total` bytes on
/// one link, against the same bytes as two halves, one a link, each link's
/// ping-pong running concurrently (each its own E1 pair). Host-timed over
/// `ROUND_TRIPS` round trips. The striped round is the slower link's: the
/// cross-link wait (a consumer waiting for two signals) is not in it.
/// (A symmetric exchange gains nothing from it: each E1 moves the same bytes.)
#[test]
#[ignore = "benchmark"]
fn ping_pong_striped() {
    pair(|p| {
        assert!(p.links.len() >= 2, "both links up");
        let links = [p.links[0], p.links[1]];
        for total in [8u32 << 10, 32 << 10, 128 << 10] {
            for striped in [false, true] {
                let used: &[Link] = if striped { &links } else { &links[..1] };
                let part = total / used.len() as u32;
                let data = pattern(total as usize, total ^ 0x33);
                p.a.write(&p.wa, p.ta, u64::from(SRC), &data).unwrap();
                p.a.write_fenced(&p.wa, p.ta, u64::from(DST), &vec![0xEE; total as usize])
                    .unwrap();
                let (ta, tb) = (p.ta, p.tb);
                let mut movers = Vec::new();
                for (i, &l) in used.iter().enumerate() {
                    let off = i as u32 * part;
                    let mut m = p.start(l);
                    m.load_queue(
                        p.b,
                        &p.wb,
                        Dir::BToA,
                        Doorbell::Ready,
                        &[Transfer {
                            src: Source::Tensix(tb, DST + off),
                            dst: Dest::Tensix(ta, DST + off),
                            len: part,
                            signal: Signal::PartnerReady,
                        }],
                        1,
                    )
                    .unwrap();
                    m.load_queue(
                        p.a,
                        &p.wa,
                        Dir::AToB,
                        Doorbell::Ready,
                        &[Transfer {
                            src: Source::Tensix(ta, SRC + off),
                            dst: Dest::Tensix(tb, DST + off),
                            len: part,
                            signal: Signal::PartnerReady,
                        }],
                        1,
                    )
                    .unwrap();
                    movers.push((m, l));
                }
                let mut us = Vec::new();
                let mut done = 0u32;
                for chain in 0..=CHAINS {
                    let to = done + ROUND_TRIPS;
                    for (m, _) in &movers {
                        m.set_queue_limit(p.b, &p.wb, Dir::BToA, to).unwrap();
                    }
                    let _ = p.b.read32(&p.wb, used[0].b.coord(), mover::queue::LIMIT);
                    let t0 = Instant::now();
                    for (m, _) in &movers {
                        m.set_queue_limit(p.a, &p.wa, Dir::AToB, to).unwrap();
                        if chain == 0 {
                            m.ring(p.a, &p.wa, Dir::AToB, 1).unwrap();
                        }
                    }
                    for (m, l) in &movers {
                        if let Err(e) =
                            m.wait_word(p.a, &p.wa, l.a, l.a.coord(), mover::queue::READY, to + 1)
                        {
                            stalled(p, used, "striped ping-pong", e);
                        }
                    }
                    if chain > 0 {
                        us.push(t0.elapsed().as_secs_f64() * 1e6 / f64::from(ROUND_TRIPS));
                    }
                    done = to;
                }
                check(
                    p,
                    total,
                    &data,
                    if striped { "striped" } else { "one link" },
                );
                hop_report(
                    if striped {
                        "F2 hop, striped over two links, Tensix -> Tensix"
                    } else {
                        "F2 hop, one link (striping's baseline), Tensix -> Tensix"
                    },
                    total,
                    us,
                );
                for &l in used {
                    p.park(l);
                }
            }
        }
    });
}

/// Pieces in the small-request meter's lists, and their sizes: a decode row's half as its face
/// rows (the row form) is two runs a tile, 32
/// bytes each in BF16 and 64 in F32.
const PIECE_COUNTS: [u32; 3] = [32, 128, 256];
const PIECE_LENS: [u32; 2] = [32, 64];
/// Pieces a tile apart's face row: consecutive pieces 1 KiB apart on both sides.
const PIECE_STRIDE: u32 = 1 << 10;

/// One end's list of the meter: `n` pieces of `len` bytes, `PIECE_STRIDE` apart, from `from` on
/// one card into the same offsets of `to` on the other, ringing the partner on arrival; or, with
/// `dense`, the same bytes as one transfer.
fn strided_entry(
    src: (NocCoord<Noc0>, u32),
    dst: (NocCoord<Noc0>, u32),
    n: u32,
    len: u32,
    dense: bool,
) -> tt_kernels::link::Entry {
    use tt_kernels::link::{Entry, Piece};
    if dense {
        return Entry::One(Transfer {
            src: Source::Tensix(src.0, src.1),
            dst: Dest::Tensix(dst.0, dst.1),
            len: n * len,
            signal: Signal::PartnerReady,
        });
    }
    Entry::Pieces {
        pieces: (0..n)
            .map(|i| Piece {
                src: Source::Tensix(src.0, src.1 + i * PIECE_STRIDE),
                dst: Dest::Tensix(dst.0, dst.1 + i * PIECE_STRIDE),
                len,
            })
            .collect(),
        signal: Signal::PartnerReady,
    }
}

/// The meter of E1's small-request rate (what the row form costs). A one-link
/// ping-pong whose transfers are `n` strided pieces of 32 or 64 bytes each way (one vectored
/// entry: a NoC read a piece on the sender, a write a piece on the receiver), against the same
/// bytes as one transfer. The slope over `n` is a piece's cost on the critical path: the row form
/// beats whole tiles where it is under the whole tiles' bytes it saves at ~22 GB/s (break-even
/// ~47 ns a piece for a `[1, 4096]` BF16 half). Checked bit for bit after each chain.
#[test]
#[ignore = "benchmark"]
fn ping_pong_pieces() {
    // 256 KiB each, inside the data arena: from the file's `DST` they would end in the mailboxes.
    const SRC: u32 = 0x4_0000;
    const DST: u32 = 0x8_0000;
    const SPAN_MAX: u32 = PIECE_COUNTS[PIECE_COUNTS.len() - 1] * PIECE_STRIDE;
    const _: () = assert!(SRC + SPAN_MAX <= DST);
    const _: () = assert!((DST + SPAN_MAX) as u64 <= tt_isa::l1::DATA.end);
    pair(|p| {
        let l = p.links[0];
        for len in PIECE_LENS {
            let mut slope = Vec::new();
            for n in PIECE_COUNTS {
                let mut hops = [0.0f64; 2];
                for dense in [true, false] {
                    let span = (n * PIECE_STRIDE) as usize;
                    let data = pattern(span, n ^ len);
                    p.a.write(&p.wa, p.ta, u64::from(SRC), &data).unwrap();
                    p.a.write_fenced(&p.wa, p.ta, u64::from(DST), &vec![0xEE; span])
                        .unwrap();
                    let (ta, tb) = (p.ta, p.tb);
                    let mut m = p.start(l);
                    let back = strided_entry((tb, DST), (ta, DST), n, len, dense);
                    m.load_entries(p.b, &p.wb, Dir::BToA, Doorbell::Ready, &[back], 1)
                        .unwrap();
                    let out = strided_entry((ta, SRC), (tb, DST), n, len, dense);
                    m.load_entries(p.a, &p.wa, Dir::AToB, Doorbell::Ready, &[out], 1)
                        .unwrap();
                    let rtt = chains(
                        p,
                        &m,
                        (Dir::AToB, l),
                        (Dir::BToA, l),
                        (l.a.coord(), mover::queue::READY),
                    );
                    // What the pieces moved, and nothing between them.
                    let mut got = vec![0u8; span];
                    p.a.read(&p.wa, p.ta, u64::from(DST), &mut got).unwrap();
                    for i in 0..n as usize {
                        let at = if dense {
                            i * len as usize
                        } else {
                            i * PIECE_STRIDE as usize
                        };
                        let piece = at..at + len as usize;
                        assert!(
                            got[piece.clone()] == data[piece],
                            "{n} x {len} B, piece {i}"
                        );
                    }
                    if !dense {
                        let gap = len as usize..PIECE_STRIDE as usize;
                        assert!(got[gap].iter().all(|&v| v == 0xEE), "a gap written");
                    }
                    let hop = Stats::of(rtt.iter().map(|v| v / 2.0));
                    hops[usize::from(!dense)] = hop.median;
                    report(
                        &format!(
                            "F2 small requests, one link, {n} x {len} B {}, a hop",
                            if dense {
                                "as one transfer"
                            } else {
                                "as strided pieces"
                            }
                        ),
                        "us",
                        "host",
                        hop,
                    );
                    p.park(l);
                }
                println!(
                    "MEASURE small requests {n} x {len} B: pieces {:.3} us, one transfer {:.3} us, \
                     {:.1} ns a piece over the transfer",
                    hops[1],
                    hops[0],
                    (hops[1] - hops[0]) * 1e3 / f64::from(n)
                );
                slope.push((n, hops[1]));
            }
            let (first, last) = (slope[0], slope[slope.len() - 1]);
            println!(
                "MEASURE small requests {len} B: {:.1} ns a piece (the slope from {} to {} pieces)",
                (last.1 - first.1) * 1e3 / f64::from(last.0 - first.0),
                first.0,
                last.0
            );
        }
    });
}
