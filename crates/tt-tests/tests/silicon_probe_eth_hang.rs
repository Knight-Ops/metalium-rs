//! Why an E1 stops (`docs/plans/tensor-parallelism.md`, "E1 hangs"): stress
//! runs that each change one factor, and a dump that says where it stopped.
//!
//! `cargo xtask silicon --release --device all --include-ignored --filter silicon_probe_eth_hang::<test>`
//!
//! Run `1795962852`'s `ping_pong_striped` (second process) stopped card 1's E1
//! at the X 3 end inside its receive of transfer 2,014: heartbeat frozen, no
//! error, two links each running a ping-pong of half the data into the same
//! two Tensix tiles. Runs `1795960810` and `1795962800` (`exchange`) lost an
//! atomic addition mid-run. Ethernet cores expose no `pc`
//! (`EthernetTile/BabyRISCV/README.md`), so the image keeps a breadcrumb
//! (`queue::PHASE`: the step its loop is in), bounds every NoC wait
//! (`error::NOC`, with the count still outstanding), and checks each
//! signal's returned old value (`queue::ANOMALIES`); the host reads every
//! end's NIU from outside (`Mover::niu`: per-ID outstanding counts, the
//! completion counters, the initiators).
//!
//! The tests, one factor each (each a "lane" is one link's ping-pong, card 0
//! -> card 1 -> card 0, each E1 both sending and landing):
//! * `e0_noc_activity`: no traffic; every Ethernet tile's NIU sampled for a
//!   second with E1 parked, then idle in its loop. Counters that move are
//!   another core's -- E0's base firmware -- on the NIU E1 uses.
//! * `one_link_noc0` (and `_noc1`): one lane (stage 1 passed this).
//! * `two_links_no_noc`: two lanes from staging to landing buffers: the links
//!   and E1s only, no NoC request for data.
//! * `two_links_own_tiles`: two lanes, each its own Tensix tiles.
//! * `two_links_shared_tiles_noc0` (and `_noc1`): two lanes into the same two tiles (the
//!   striped run that hung).
//! * `exchange_tensix_bells_noc0` (and `_noc1`) / `exchange_local_bells_noc0`: the two-card exchange
//!   with its doorbells Tensix credit words read over the NoC and added to by
//!   NoC atomics (the runs that lost an addition), against each sender's own
//!   doorbell added to by the other link's E1 (`Signal::Ethernet`).
//!
//! Each runs `CHAINS` chains of `ROUND_TRIPS` at 4 and 64 KiB, three times
//! with fresh movers, checks the data, and prints every receiver's anomaly
//! count even when it passes.

#![cfg(feature = "silicon")]

use std::time::{Duration, Instant};

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::eth::{mover, EthTile};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::link::{Dest, Dir, Doorbell, Link, LinkError, Mover, Signal, Source, Transfer};
use tt_tests::bench::{pattern, with_cards};
use tt_tests::harness::{tile, Dev};

const SIZES: [u32; 2] = [4 << 10, 64 << 10];
const ROUND_TRIPS: u32 = 10_000;
const CHAINS: u32 = 5;
const REPEATS: usize = 3;
const CREDIT: u32 = tt_isa::dm::CREDITS as u32;
const SRC: u32 = 0x8_0000;
const DST: u32 = 0x10_0000;

struct Pair<'a> {
    a: &'a mut Dev<'static>,
    b: &'a mut Dev<'static>,
    wa: Window,
    wb: Window,
    links: Vec<Link>,
    /// The NoC every E1 of this test issues on.
    niu: Niu,
}

fn pair(f: impl FnOnce(&mut Pair<'_>)) {
    pair_on(Niu::Noc1, f)
}

fn pair_on(niu: Niu, f: impl FnOnce(&mut Pair<'_>)) {
    with_cards(|a, b| {
        let wa = a.alloc_window(WindowKind::TwoMib).unwrap();
        let wb = b.alloc_window(WindowKind::TwoMib).unwrap();
        let links = tt_tests::bench::wait_for_links(a, &wa, b, &wb, 2, Duration::from_secs(10));
        println!(
            "MEASURE links: X {} <-> X {}, X {} <-> X {}",
            links[0].a.x(),
            links[0].b.x(),
            links[1].a.x(),
            links[1].b.x()
        );
        let mut p = Pair {
            a,
            b,
            wa,
            wb,
            links,
            niu,
        };
        println!("MEASURE E1s on {niu:?}");
        for (card, d, w) in [(0, &mut *p.a, &p.wa), (1, &mut *p.b, &p.wb)] {
            println!(
                "MEASURE firmware card {card}: {}",
                firmware_versions(d, w, &p.links, card)
            );
        }
        p.health("before");
        f(&mut p);
        p.health("after");
    });
}

impl Pair<'_> {
    /// Every linked tile's link health (retrains, flaps, resends, drops).
    fn health(&mut self, when: &str) {
        for l in self.links.clone() {
            let a = Mover::link_health(self.a, &self.wa, l.a);
            let b = Mover::link_health(self.b, &self.wb, l.b);
            println!("MEASURE link health {when}, card 0 X {}: {a:?}", l.a.x());
            println!("MEASURE link health {when}, card 1 X {}: {b:?}", l.b.x());
        }
    }

    /// On NoC #0 only through the named negative-control door: the `_noc0`
    /// tests reproduce H1's failure on purpose.
    fn start(&mut self, l: Link) -> Mover {
        if self.niu == Niu::Noc0 {
            return Mover::start_noc0_negative_control(
                self.a,
                &self.wa,
                self.b,
                &self.wb,
                l,
                tt_firmware_images::ETH_E1,
            )
            .unwrap();
        }
        Mover::start_on(
            self.a,
            &self.wa,
            self.b,
            &self.wb,
            l,
            tt_firmware_images::ETH_E1,
            self.niu,
        )
        .unwrap()
    }

    fn park(&mut self, l: Link) {
        tt_kernels::link::park_quiesced(self.a, &self.wa, l.a).unwrap();
        tt_kernels::link::park_quiesced(self.b, &self.wb, l.b).unwrap();
    }

    /// Every end of `links`: mailbox and NIU, twice 20 ms apart, then the
    /// words in `words` (card, tile, address) on each sample.
    fn dump(&mut self, links: &[Link], words: &[(usize, NocCoord<Noc0>, u32)], what: &str) {
        for sample in 0..2 {
            for l in links {
                for (card, end) in [(0, l.a), (1, l.b)] {
                    let (d, w) = if card == 0 {
                        (&mut *self.a, &self.wa)
                    } else {
                        (&mut *self.b, &self.wb)
                    };
                    let st = Mover::state(d, w, end);
                    let niu = (Mover::niu(d, w, end), Mover::niu1(d, w, end));
                    let health = Mover::link_health(d, w, end);
                    println!(
                        "MEASURE dump {what}, sample {sample}, card {card} X {} link: {health:?}",
                        end.x()
                    );
                    println!(
                        "MEASURE dump {what}, sample {sample}, card {card} X {}: {st:?}",
                        end.x()
                    );
                    println!(
                        "MEASURE dump {what}, sample {sample}, card {card} X {} NIU #0, #1: {niu:?}",
                        end.x()
                    );
                }
            }
            for &(card, t, addr) in words {
                let v = if card == 0 {
                    self.a.read32(&self.wa, t, u64::from(addr))
                } else {
                    self.b.read32(&self.wb, t, u64::from(addr))
                };
                println!(
                    "MEASURE dump {what}, sample {sample}, card {card} word {t:?} {addr:#x}: {v:?}"
                );
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn stalled(
        &mut self,
        links: &[Link],
        words: &[(usize, NocCoord<Noc0>, u32)],
        what: &str,
        e: LinkError,
    ) -> ! {
        self.dump(links, words, what);
        for l in links {
            self.park(*l);
        }
        panic!("{what}: {e}");
    }
}

/// One lane's endpoints: Tensix tiles on cards 0 and 1, or the staging and
/// landing buffers (no NoC request for data).
#[derive(Copy, Clone)]
enum Ends {
    Tensix {
        ta: NocCoord<Noc0>,
        tb: NocCoord<Noc0>,
        off: u32,
    },
    Buffers,
}

/// Independent ping-pongs, one a lane, all running at once.
fn lanes(p: &mut Pair<'_>, lanes: &[(Link, Ends)], len: u32, what: &str) {
    let links: Vec<Link> = lanes.iter().map(|l| l.0).collect();
    for rep in 0..REPEATS {
        let mut movers = Vec::new();
        let mut data = Vec::new();
        for &(l, ends) in lanes {
            let d = pattern(len as usize, len ^ rep as u32 ^ l.a.x() as u32);
            let (fwd, back) = match ends {
                Ends::Tensix { ta, tb, off } => {
                    p.a.write(&p.wa, ta, u64::from(SRC + off), &d).unwrap();
                    p.a.write_fenced(&p.wa, ta, u64::from(DST + off), &vec![0xEE; len as usize])
                        .unwrap();
                    (
                        (Source::Tensix(ta, SRC + off), Dest::Tensix(tb, DST + off)),
                        (Source::Tensix(tb, DST + off), Dest::Tensix(ta, DST + off)),
                    )
                }
                Ends::Buffers => (
                    (Source::Staged, Dest::Landed),
                    (Source::Staged, Dest::Landed),
                ),
            };
            let mut m = p.start(l);
            if matches!(ends, Ends::Buffers) {
                m.stage(p.a, &p.wa, Dir::AToB, &d).unwrap();
                m.stage(p.b, &p.wb, Dir::BToA, &d).unwrap();
            }
            m.load_queue(
                p.b,
                &p.wb,
                Dir::BToA,
                Doorbell::Ready,
                &[Transfer {
                    src: back.0,
                    dst: back.1,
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
                    src: fwd.0,
                    dst: fwd.1,
                    len,
                    signal: Signal::PartnerReady,
                }],
                1,
            )
            .unwrap();
            movers.push((m, l, ends));
            data.push(d);
        }
        let label = format!("{what} {} KiB, repeat {rep}", len >> 10);
        let mut done = 0u32;
        let t0 = Instant::now();
        for chain in 0..CHAINS {
            let to = done + ROUND_TRIPS;
            for (m, l, _) in &movers {
                m.set_queue_limit(p.b, &p.wb, Dir::BToA, to).unwrap();
                let _ = p.b.read32(&p.wb, l.b.coord(), mover::queue::LIMIT).unwrap();
            }
            for (m, _, _) in &movers {
                m.set_queue_limit(p.a, &p.wa, Dir::AToB, to).unwrap();
                if chain == 0 {
                    m.ring(p.a, &p.wa, Dir::AToB, 1).unwrap();
                }
            }
            for (m, l, _) in &movers {
                if let Err(e) =
                    m.wait_word(p.a, &p.wa, l.a, l.a.coord(), mover::queue::READY, to + 1)
                {
                    p.stalled(&links, &[], &format!("{label}, chain {chain}"), e);
                }
            }
            done = to;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(done);
        for ((_, l, ends), d) in movers.iter().zip(&data) {
            if let Ends::Tensix { ta, off, .. } = ends {
                let mut got = vec![0u8; len as usize];
                p.a.read(&p.wa, *ta, u64::from(DST + off), &mut got)
                    .unwrap();
                assert!(&got == d, "{label}: link X {}'s round trip", l.a.x());
            }
        }
        println!("MEASURE {label}: {done} round trips a lane, {us:.2} us each, passed");
        for l in &links {
            p.park(*l);
        }
    }
}

fn run(f: impl Fn(&mut Pair<'_>) -> Vec<(Link, Ends)>, what: &str) {
    run_on(Niu::Noc1, f, what)
}

fn run_on(niu: Niu, f: impl Fn(&mut Pair<'_>) -> Vec<(Link, Ends)>, what: &str) {
    pair_on(niu, |p| {
        let l = f(p);
        for len in SIZES {
            lanes(p, &l, len, what);
        }
    });
}

#[test]
#[ignore = "probe"]
fn one_link_noc0() {
    run_on(
        Niu::Noc0,
        |p| {
            let (ta, tb) = (tile(p.a, 3, 4), tile(p.b, 4, 4));
            vec![(p.links[0], Ends::Tensix { ta, tb, off: 0 })]
        },
        "one link",
    );
}

#[test]
#[ignore = "probe"]
fn two_links_no_noc() {
    run(
        |p| vec![(p.links[0], Ends::Buffers), (p.links[1], Ends::Buffers)],
        "two links, no NoC data",
    );
}

#[test]
#[ignore = "probe"]
fn two_links_own_tiles() {
    run(
        |p| {
            let (ta0, tb0) = (tile(p.a, 3, 4), tile(p.b, 4, 4));
            let (ta1, tb1) = (tile(p.a, 3, 5), tile(p.b, 4, 5));
            vec![
                (
                    p.links[0],
                    Ends::Tensix {
                        ta: ta0,
                        tb: tb0,
                        off: 0,
                    },
                ),
                (
                    p.links[1],
                    Ends::Tensix {
                        ta: ta1,
                        tb: tb1,
                        off: 0,
                    },
                ),
            ]
        },
        "two links, own tiles",
    );
}

#[test]
#[ignore = "probe"]
fn two_links_shared_tiles_noc0() {
    run_on(
        Niu::Noc0,
        |p| {
            let (ta, tb) = (tile(p.a, 3, 4), tile(p.b, 4, 4));
            vec![
                (p.links[0], Ends::Tensix { ta, tb, off: 0 }),
                (
                    p.links[1],
                    Ends::Tensix {
                        ta,
                        tb,
                        off: 64 << 10,
                    },
                ),
            ]
        },
        "two links, shared tiles",
    );
}

/// No traffic: every Ethernet tile's NIU, E1 parked and then idle in its
/// loop (started with nothing to send), each NIU sampled 300 times over 3 s
/// (base firmware's link check runs once a second). A
/// counter that moves is another core's request on that NIU.
#[test]
#[ignore = "probe"]
fn e0_noc_activity() {
    pair(|p| {
        let links = p.links.clone();
        for running in [false, true] {
            let mut movers = Vec::new();
            for l in &links {
                if running {
                    movers.push(p.start(*l));
                } else {
                    p.park(*l);
                }
            }
            for l in &links {
                for (card, end) in [(0usize, l.a), (1, l.b)] {
                    sample_niu(p, card, end, running);
                }
            }
            for l in &links {
                p.park(*l);
            }
        }
    });
}

fn sample_niu(p: &mut Pair<'_>, card: usize, end: EthTile, running: bool) {
    let (d, w) = if card == 0 {
        (&mut *p.a, &p.wa)
    } else {
        (&mut *p.b, &p.wb)
    };
    for noc in [0, 1] {
        let read = |d: &mut Dev<'_>| {
            if noc == 0 {
                Mover::niu(d, w, end).unwrap()
            } else {
                Mover::niu1(d, w, end).unwrap()
            }
        };
        let first = read(d);
        let mut changed = [0u32; 16];
        let mut outstanding_seen = [0u8; 16];
        let mut initiator0_seen = vec![first.initiator0];
        let mut last = first;
        for _ in 0..300 {
            std::thread::sleep(Duration::from_millis(10));
            let s = read(d);
            if !initiator0_seen.contains(&s.initiator0) {
                initiator0_seen.push(s.initiator0);
            }
            for i in 0..16 {
                if s.counters[i] != last.counters[i] {
                    changed[i] += 1;
                }
                outstanding_seen[i] = outstanding_seen[i].max(s.outstanding[i]);
            }
            last = s;
        }
        let deltas: Vec<u32> = (0..16)
            .map(|i| last.counters[i].wrapping_sub(first.counters[i]))
            .collect();
        println!(
        "MEASURE NIU #{noc} card {card} X {} E1 {}: counter deltas over 3 s {deltas:?}, samples that moved {changed:?}, \
         most outstanding by ID {outstanding_seen:?}, initiator 0's distinct requests {initiator0_seen:?}, cmd_ctrl {:?}",
        end.x(),
        if running { "idle in its loop" } else { "parked" },
        last.cmd_ctrl
    );
    }
}

/// The two-card exchange (`silicon_bench_eth_hop::exchange`'s), its
/// doorbells Tensix credit words (read over the NoC, added to by atomics) or
/// each sender's own (added to by the other link's E1 on its card).
fn exchange(p: &mut Pair<'_>, tensix_bells: bool) {
    let (out, home) = (p.links[0], p.links[1]);
    let (ta, tb) = (tile(p.a, 3, 4), tile(p.b, 4, 4));
    let what = if tensix_bells {
        "exchange, Tensix doorbells"
    } else {
        "exchange, local doorbells"
    };
    for len in SIZES {
        for rep in 0..REPEATS {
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
            let mut unit = [0u8; 16];
            unit[..4].copy_from_slice(&u32::from(tensix_bells).to_le_bytes());
            p.a.write_fenced(&p.wa, ta, u64::from(CREDIT), &unit)
                .unwrap();
            p.b.write_fenced(&p.wb, tb, u64::from(CREDIT), &unit)
                .unwrap();
            let mut mo = p.start(out);
            let mut mh = p.start(home);
            let (bell_o, bell_h, sig_o, sig_h) = if tensix_bells {
                (
                    Doorbell::Tensix(ta, CREDIT),
                    Doorbell::Tensix(tb, CREDIT),
                    Signal::Tensix(tb, CREDIT),
                    Signal::Tensix(ta, CREDIT),
                )
            } else {
                // Each sender's own doorbell, set to 1 (fenced) before its
                // queue loads; the other card's arrivals add to it.
                for (d, w, e) in [(&mut *p.a, &p.wa, out.a), (&mut *p.b, &p.wb, home.b)] {
                    d.write32(w, e.coord(), mover::queue::READY, 1).unwrap();
                    let _ = d.read32(w, e.coord(), mover::queue::READY).unwrap();
                }
                (
                    Doorbell::Ready,
                    Doorbell::Ready,
                    Signal::Ethernet(home.b),
                    Signal::Ethernet(out.a),
                )
            };
            mo.load_queue(
                p.a,
                &p.wa,
                Dir::AToB,
                bell_o,
                &[Transfer {
                    src: Source::Tensix(ta, DST),
                    dst: Dest::Tensix(tb, DST),
                    len,
                    signal: sig_o,
                }],
                1,
            )
            .unwrap();
            mh.load_queue(
                p.b,
                &p.wb,
                Dir::BToA,
                bell_h,
                &[Transfer {
                    src: Source::Tensix(tb, DST + len),
                    dst: Dest::Tensix(ta, DST + len),
                    len,
                    signal: sig_h,
                }],
                1,
            )
            .unwrap();
            let label = format!("{what} {} KiB, repeat {rep}", len >> 10);
            let words = [(0usize, ta, CREDIT), (1usize, tb, CREDIT)];
            let mut done = 0u32;
            let t0 = Instant::now();
            for chain in 0..CHAINS {
                let to = done + ROUND_TRIPS;
                mh.set_queue_limit(p.b, &p.wb, Dir::BToA, to).unwrap();
                mo.set_queue_limit(p.a, &p.wa, Dir::AToB, to).unwrap();
                // Both senders sent `to` and both receivers signalled `to`:
                // E1's own counters, so the host reads no word an E1 adds to.
                let waits = [
                    (0usize, out.a, mover::queue::ISSUED),
                    (1, home.b, mover::queue::ISSUED),
                    (1, out.b, mover::queue::SIGNALLED),
                    (0, home.a, mover::queue::SIGNALLED),
                ];
                for (card, end, at) in waits {
                    let r = if card == 0 {
                        mo.wait_word(p.a, &p.wa, end, end.coord(), at, to)
                    } else {
                        mo.wait_word(p.b, &p.wb, end, end.coord(), at, to)
                    };
                    if let Err(e) = r {
                        p.stalled(&[out, home], &words, &format!("{label}, chain {chain}"), e);
                    }
                }
                done = to;
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(done);
            let whole: Vec<u8> = h0.iter().chain(&h1).copied().collect();
            for (d, w, t, card) in [(&mut *p.a, &p.wa, ta, 0), (&mut *p.b, &p.wb, tb, 1)] {
                let mut got = vec![0u8; 2 * len as usize];
                d.read(w, t, u64::from(DST), &mut got).unwrap();
                assert!(got == whole, "{label}: card {card}");
            }
            let ra = Mover::state(p.a, &p.wa, home.a).unwrap();
            let rb = Mover::state(p.b, &p.wb, out.b).unwrap();
            println!(
                "MEASURE {label}: {done} rounds, {us:.2} us each, passed; receivers' anomalies card 0 {} {:?}, card 1 {} {:?}",
                ra.anomalies, ra.anomaly, rb.anomalies, rb.anomaly
            );
            p.park(out);
            p.park(home);
        }
    }
}

#[test]
#[ignore = "probe"]
fn exchange_tensix_bells_noc0() {
    pair_on(Niu::Noc0, |p| exchange(p, true));
}

#[test]
#[ignore = "probe"]
fn exchange_local_bells_noc0() {
    // `Signal::Ethernet` is NoC #0 only (an Ethernet tile's NoC #1
    // coordinate is not established): a factor test of H1's era.
    pair_on(Niu::Noc0, |p| exchange(p, false));
}

/// [`two_links_shared_tiles_noc0`] with every E1 on NoC #1 (H1's decisive test:
/// nothing on base firmware's NoC #0).
#[test]
#[ignore = "probe"]
fn two_links_shared_tiles_noc1() {
    run_on(
        Niu::Noc1,
        |p| {
            let (ta, tb) = (tile(p.a, 3, 4), tile(p.b, 4, 4));
            vec![
                (p.links[0], Ends::Tensix { ta, tb, off: 0 }),
                (
                    p.links[1],
                    Ends::Tensix {
                        ta,
                        tb,
                        off: 64 << 10,
                    },
                ),
            ]
        },
        "two links, shared tiles, NoC #1",
    );
}

/// [`exchange_tensix_bells_noc0`] with every E1 on NoC #1.
#[test]
#[ignore = "probe"]
fn exchange_tensix_bells_noc1() {
    pair_on(Niu::Noc1, |p| exchange(p, true));
}

/// [`one_link_noc0`] with both E1s on NoC #1: the first thing to run with E1 off
/// NoC #0 on silicon (Tensix reads and writes, local doorbells, no atomics).
#[test]
#[ignore = "probe"]
fn one_link_noc1() {
    run_on(
        Niu::Noc1,
        |p| {
            let (ta, tb) = (tile(p.a, 3, 4), tile(p.b, 4, 4));
            vec![(p.links[0], Ends::Tensix { ta, tb, off: 0 })]
        },
        "one link, NoC #1",
    );
}

/// The card's firmware versions (roadmap F18), from ARC telemetry and, for the
/// Ethernet firmware, each linked tile's boot results too (`eth_fw_ver`, word
/// 239: `patch | minor << 8 | major << 16`), so the two sources check each
/// other.
fn firmware_versions(d: &mut Dev<'_>, w: &Window, links: &[Link], card: usize) -> String {
    use tt_device::telemetry::TelemetryTable;
    use tt_isa::arc::tag;
    let table = TelemetryTable::read(d, w).unwrap();
    let mut out = String::new();
    for (name, t) in [
        ("ETH_FW", tag::ETH_FW_VERSION),
        ("DM_APP_FW", tag::DM_APP_FW_VERSION),
        ("FLASH_BUNDLE", tag::FLASH_BUNDLE_VERSION),
        ("CM_FW", tag::CM_FW_VERSION),
    ] {
        let v = table.read_tag(d, w, t).unwrap();
        out += &format!("{name} {v:#x?}; ");
    }
    for l in links {
        let e = if card == 0 { l.a } else { l.b };
        let v = d
            .read32(w, e.coord(), tt_isa::eth::BOOT_RESULTS + 239 * 4)
            .unwrap();
        out += &format!(
            "X {} boot eth_fw_ver {}.{}.{} ({v:#x}); ",
            e.x(),
            (v >> 16) & 0xFF,
            (v >> 8) & 0xFF,
            v & 0xFF
        );
    }
    out
}
