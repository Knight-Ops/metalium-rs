//! What the benchmarks share: statistics, the peaks a number is held against,
//! the conditions it was measured under, and one output format.
//!
//! Every benchmark prints a human `MEASURE` line, as the Phase 9 ones always
//! have, and a `BENCH {json}` line beside it that `cargo xtask bench` collects
//! into `target/silicon/bench/`. A throughput carries the peak it is measured
//! against and the fraction of it reached; a peak carries where it came from.
//!
//! Device-timed numbers are counter cycles. They are converted with the rate
//! [`Conditions::measure`] measured for the counter against the host's clock,
//! which is what the counter actually did, not with the AICLK telemetry claims
//! (printed beside it, as a cross-check).

use std::fmt::Write as _;
use std::time::Duration;

/// Repetitions per measurement, after one warm-up.
pub const REPS: usize = 9;

pub fn mbps(bytes: usize, t: Duration) -> f64 {
    bytes as f64 / t.as_secs_f64() / 1e6
}

pub fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

/// Xorshift bytes: no two 4-byte words of a buffer alike in practice, so a move
/// that lands at the wrong offset does not compare equal.
pub fn pattern(len: usize, seed: u32) -> Vec<u8> {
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

/// The median and spread of a set of samples.
#[derive(Copy, Clone, Debug)]
pub struct Stats {
    pub n: usize,
    pub median: f64,
    pub p10: f64,
    pub p90: f64,
}

impl Stats {
    pub fn of(samples: impl IntoIterator<Item = f64>) -> Stats {
        let mut v: Vec<f64> = samples.into_iter().collect();
        assert!(!v.is_empty(), "no samples");
        v.sort_by(|a, b| a.partial_cmp(b).expect("a sample is NaN"));
        let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
        Stats {
            n: v.len(),
            median: at(0.5),
            p10: at(0.1),
            p90: at(0.9),
        }
    }

    pub fn of_durations(samples: impl IntoIterator<Item = Duration>) -> Stats {
        Stats::of(samples.into_iter().map(|d| d.as_secs_f64() * 1e6))
    }

    /// Each sample mapped through `f` (cycles to microseconds, say). Order is
    /// kept for a monotonic `f`; a decreasing one swaps the percentiles.
    pub fn map(self, f: impl Fn(f64) -> f64) -> Stats {
        let (a, b) = (f(self.p10), f(self.p90));
        Stats {
            n: self.n,
            median: f(self.median),
            p10: a.min(b),
            p90: a.max(b),
        }
    }
}

/// A theoretical ceiling, in bytes per second, and where the figure comes from.
#[derive(Clone, Debug)]
pub struct Peak {
    pub name: &'static str,
    pub bytes_per_sec: f64,
    pub source: String,
}

/// What a run measured under. Printed once per benchmark, and attached to every
/// `BENCH` line so a number is never separated from its clock.
#[derive(Clone, Debug, Default)]
pub struct Conditions {
    pub card: u16,
    /// AICLK as ARC telemetry reports it (tag 14), MHz.
    pub aiclk_mhz: Option<u32>,
    /// The tile counter's rate, measured against the host's clock, MHz.
    pub counter_mhz: f64,
    /// GDDR data rate (tag 23), MT/s.
    pub gddr_mts: Option<u32>,
    /// Enabled GDDR channels (tag 36's set bits).
    pub gddr_channels: Option<u32>,
    pub sha: String,
    pub release: bool,
}

impl Conditions {
    /// The tile counter's rate in cycles per microsecond.
    pub fn cycles_per_us(&self) -> f64 {
        self.counter_mhz
    }

    pub fn cycles_to_us(&self, cycles: f64) -> f64 {
        cycles / self.counter_mhz
    }

    /// Bytes per second for `bytes` moved in `cycles` of the tile counter.
    pub fn rate(&self, bytes: f64, cycles: f64) -> f64 {
        bytes / (cycles / (self.counter_mhz * 1e6))
    }

    /// One NIU's link into its router: one 512-bit flit per NoC cycle
    /// (`WormholeB0/NoC/README.md`), at AICLK -- the NoC runs at 1.35 GHz
    /// (`NoC/README.md`), and 1350 MHz is the busy AICLK here (divergence
    /// row N). Raw: a 16 KiB packet's header flit costs 1/257 of it.
    pub fn noc_link(&self) -> Peak {
        let mhz = self.aiclk_mhz.map_or(self.counter_mhz, f64::from);
        Peak {
            name: "noc_link",
            bytes_per_sec: 64.0 * mhz * 1e6,
            source: format!("64 B/flit x 1 flit/cycle x {mhz:.0} MHz (NoC/README.md)"),
        }
    }

    /// [`Conditions::noc_link`] in both directions at once: an NIU's link to
    /// its router carries a flit a cycle each way, so a tile reading and
    /// writing together can move twice what either alone does.
    pub fn noc_link_both(&self) -> Peak {
        let one = self.noc_link();
        Peak {
            name: "noc_link_both",
            bytes_per_sec: 2.0 * one.bytes_per_sec,
            source: format!("2 directions x {}", one.source),
        }
    }

    /// One GDDR6 channel. 32 GiB over 8 channels is one 32 Gb device each,
    /// and a GDDR6 device is x32 (two x16 channels): 32 pins at the data rate.
    /// The x32 is reasoned, not published for Blackhole.
    pub fn gddr_channel(&self) -> Option<Peak> {
        let mts = f64::from(self.gddr_mts?);
        Some(Peak {
            name: "gddr_channel",
            bytes_per_sec: mts * 1e6 * 32.0 / 8.0,
            source: format!(
                "{mts:.0} MT/s (tag 23) x 32 pins / 8 (one x32 device per channel, reasoned)"
            ),
        })
    }

    /// Every enabled channel at once.
    pub fn gddr_card(&self) -> Option<Peak> {
        let ch = self.gddr_channel()?;
        let n = f64::from(self.gddr_channels?);
        Some(Peak {
            name: "gddr_card",
            bytes_per_sec: ch.bytes_per_sec * n,
            source: format!("{n:.0} channels (tag 36) x {}", ch.source),
        })
    }

    /// One Ethernet tile's port: 400 GbE (`BlackholeA0/README.md:7`), raw --
    /// before any framing or TT-link protocol overhead.
    pub fn eth_link() -> Peak {
        Peak {
            name: "eth_link",
            bytes_per_sec: 400e9 / 8.0,
            source: "400 GbE per Ethernet tile (BlackholeA0/README.md:7)".into(),
        }
    }

    /// One QSFP-DD port: its pair of Ethernet tiles, 800 GbE.
    pub fn eth_port() -> Peak {
        Peak {
            name: "eth_800g",
            bytes_per_sec: 800e9 / 8.0,
            source: "2 Ethernet tiles per QSFP-DD port (BlackholeA0/README.md:7)".into(),
        }
    }

    pub fn print(&self) {
        println!(
            "MEASURE conditions: card {} | AICLK {:?} MHz (telemetry) | counter {:.1} MHz (measured) | GDDR {:?} MT/s x {:?} ch | {} | {}",
            self.card,
            self.aiclk_mhz,
            self.counter_mhz,
            self.gddr_mts,
            self.gddr_channels,
            if self.release { "release" } else { "DEBUG -- not a number to quote" },
            self.sha
        );
        let mut j = String::from("{\"kind\":\"conditions\"");
        let _ = write!(
            j,
            ",\"card\":{},\"aiclk_mhz\":{},\"counter_mhz\":{:.3},\"gddr_mts\":{},\"gddr_channels\":{},\"sha\":\"{}\",\"release\":{}}}",
            self.card,
            opt(self.aiclk_mhz),
            self.counter_mhz,
            opt(self.gddr_mts),
            opt(self.gddr_channels),
            escape(&self.sha),
            self.release
        );
        println!("BENCH {j}");
    }
}

fn opt(v: Option<u32>) -> String {
    v.map_or_else(|| "null".into(), |v| v.to_string())
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// The source tree's commit, and whether it has local changes.
pub fn git_sha() -> String {
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let sha = run(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty =
        run(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    if dirty {
        format!("{sha}+dirty")
    } else {
        sha
    }
}

/// One result. `value` is in `unit`; with a `peak`, `bytes_per_sec` is what is
/// held against it (for a throughput, the median's).
pub struct Record<'a> {
    pub key: &'a str,
    pub unit: &'a str,
    pub stats: Stats,
    pub bytes_per_sec: Option<f64>,
    pub peak: Option<&'a Peak>,
    /// How it was timed: `device` (tile counter) or `host` (`Instant`).
    pub timed: &'a str,
}

impl Record<'_> {
    pub fn emit(&self) {
        let s = &self.stats;
        let mut line = format!(
            "MEASURE [{}] {:<44} {:>10.3} {} (p10 {:.3}, p90 {:.3}, n {})",
            self.timed, self.key, s.median, self.unit, s.p10, s.p90, s.n
        );
        if let Some(bps) = self.bytes_per_sec {
            let _ = write!(line, " | {:.2} GB/s", bps / 1e9);
            if let Some(p) = self.peak {
                let _ = write!(
                    line,
                    " = {:.1}% of {} {:.1} GB/s",
                    100.0 * bps / p.bytes_per_sec,
                    p.name,
                    p.bytes_per_sec / 1e9
                );
            }
        }
        println!("{line}");
        let mut j = format!(
            "{{\"kind\":\"result\",\"key\":\"{}\",\"unit\":\"{}\",\"timed\":\"{}\",\"median\":{},\"p10\":{},\"p90\":{},\"n\":{}",
            escape(self.key),
            escape(self.unit),
            self.timed,
            s.median,
            s.p10,
            s.p90,
            s.n
        );
        if let Some(bps) = self.bytes_per_sec {
            let _ = write!(j, ",\"gbps\":{:.4}", bps / 1e9);
        }
        // The measured-choice file the result's products chose by (`tt_kernels::cache::build`):
        // two results made with different files may differ by a schedule, not by the change
        // compared (`cargo xtask bench-diff` says so).
        if let Some(c) = tt_kernels::tensor::block_cache() {
            let _ = write!(j, ",\"block_cache\":\"{}\"", escape(&c.fingerprint));
        }
        if let Some(p) = self.peak {
            let _ = write!(
                j,
                ",\"peak\":\"{}\",\"peak_gbps\":{:.4},\"peak_source\":\"{}\"",
                p.name,
                p.bytes_per_sec / 1e9,
                escape(&p.source)
            );
            if let Some(bps) = self.bytes_per_sec {
                let _ = write!(j, ",\"pct_of_peak\":{:.2}", 100.0 * bps / p.bytes_per_sec);
            }
        }
        j.push('}');
        println!("BENCH {j}");
    }
}

/// A latency or count, with no peak.
pub fn report(key: &str, unit: &str, timed: &str, stats: Stats) {
    Record {
        key,
        unit,
        stats,
        bytes_per_sec: None,
        peak: None,
        timed,
    }
    .emit();
}

/// The median of `samples` host-timed `replay` + `sync` of `trace`, after `warmups`, in
/// microseconds.
pub fn replay_us<T: tt_device::Transport>(
    s: &mut tt_kernels::session::Session<T>,
    trace: tt_kernels::trace::TraceId,
    warmups: usize,
    samples: usize,
) -> f64 {
    let mut v: Vec<f64> = (0..warmups + samples)
        .map(|_| {
            let t = std::time::Instant::now();
            s.replay(trace).unwrap();
            s.sync().unwrap();
            t.elapsed().as_secs_f64() * 1e6
        })
        .skip(warmups)
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// One op's time on the card, in microseconds: a trace of `reps` copies of `op` against a trace of
/// one, each replayed `warmups` + `samples` times (medians), the difference over `reps - 1`. A
/// replay's start and the host's sync drop out, so an op of a few microseconds is timed as the
/// card runs it inside a longer trace (tt-metal's `ttnn_parity` scripts time the same slope).
pub fn trace_slope_us<T: tt_device::Transport>(
    s: &mut tt_kernels::session::Session<T>,
    reps: usize,
    warmups: usize,
    samples: usize,
    mut op: impl FnMut(&mut tt_kernels::session::Session<T>),
) -> f64 {
    assert!(reps > 1, "a slope needs at least two copies");
    let mut trace = |s: &mut tt_kernels::session::Session<T>, n: usize| {
        s.begin_trace().unwrap();
        for _ in 0..n {
            op(s);
        }
        s.end_trace().unwrap()
    };
    let one = trace(s, 1);
    let many = trace(s, reps);
    let (t1, tn) = (
        replay_us(s, one, warmups, samples),
        replay_us(s, many, warmups, samples),
    );
    s.release_trace(one).unwrap();
    s.release_trace(many).unwrap();
    (tn - t1) / (reps - 1) as f64
}

/// A throughput from `bytes` moved per sample of `us` microseconds, against
/// `peak`. The stats printed are the microseconds; the rate is the median's.
pub fn report_rate(key: &str, timed: &str, bytes: f64, us: Stats, peak: Option<&Peak>) {
    Record {
        key,
        unit: "us",
        stats: us,
        bytes_per_sec: Some(bytes / (us.median * 1e-6)),
        peak,
        timed,
    }
    .emit();
}

/// Where a [`UnitStream`] reads and lands: from `base` in each channel, into a ring of whole entries
/// from `l1`, `l1_span` bytes long.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamRegion {
    pub base: u64,
    pub l1: u32,
    pub l1_span: u32,
}

/// The channels a [`UnitStream`] deals its units over: all eight.
pub const UNIT_STREAM_CHANNELS: usize = 8;

/// One decode product's weight share on each of `units` units, as the per-unit GDDR read meter
/// streams it (`silicon_bench_memory::decode_unit_read_rate`, its mechanics gated on ttsim by
/// `step301_unit_read_meter`; `docs/guide/multi-card.md`).
///
/// Unit `t`'s share is `entries` plain `READ`s of `len` bytes, contiguous in channel
/// `(t + shift) % 8`, as a weight laid by column keeps column `j` in channel `j % 8`; the units
/// sharing a channel are stacked by `t / 8` from the region's base. A unit reads its share front to
/// back, the port rotating `i % 3` as `record::GATHER`'s does (the mover maps the port NoC #0 does
/// not own to one it does, `DramChannel::port_for`: reads stay on NoC #0's endpoints). Entry `i`
/// lands in ring slot `i % slots`. `shift` moves one unit over the channels: a lone reader's rate by
/// the channel it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitStream {
    pub units: usize,
    pub len: u32,
    pub entries: u32,
    pub shift: u8,
    pub at: StreamRegion,
}

impl UnitStream {
    /// `bytes` a unit, rounded up to whole `len`-byte entries, on `units` units; refused by name
    /// where the meter could not run it as one list a unit or could not check what landed.
    pub fn new(
        units: usize,
        bytes: u32,
        len: u32,
        shift: u8,
        at: StreamRegion,
    ) -> Result<UnitStream, String> {
        let refuse = |why: String| Err(format!("unit stream: {why}"));
        if units == 0 || bytes == 0 {
            return refuse(format!("{units} units of {bytes} bytes: nothing to read"));
        }
        if len == 0 || len % 64 != 0 {
            return refuse(format!(
                "entries of {len} bytes: a positive multiple of 64, as every tile slot is"
            ));
        }
        if len > at.l1_span {
            return refuse(format!(
                "entries of {len} bytes: larger than the {}-byte ring",
                at.l1_span
            ));
        }
        if shift as usize >= UNIT_STREAM_CHANNELS {
            return refuse(format!("a shift of {shift}: below {UNIT_STREAM_CHANNELS}"));
        }
        let entries = bytes.div_ceil(len);
        // One list a unit: its barrier, then its reads.
        let most = tt_isa::dm::LIST_MAX - 1;
        if entries > most {
            return refuse(format!(
                "{entries} entries of {len} bytes: a list holds {most} after its barrier"
            ));
        }
        let s = UnitStream {
            units,
            len,
            entries,
            shift,
            at,
        };
        if s.at.base + s.extent() > u64::from(u32::MAX) {
            return refuse(format!(
                "{} bytes a channel from {:#x}: past a read's 32-bit offset",
                s.extent(),
                s.at.base
            ));
        }
        Ok(s)
    }

    /// The bytes a unit reads: whole entries.
    pub fn bytes(&self) -> u64 {
        u64::from(self.entries) * u64::from(self.len)
    }

    /// The index (into the channels' list) of the channel unit `t` reads.
    pub fn channel(&self, t: usize) -> usize {
        (t + self.shift as usize) % UNIT_STREAM_CHANNELS
    }

    /// Where unit `t`'s entry `i` reads in its channel.
    pub fn offset(&self, t: usize, i: u32) -> u64 {
        self.at.base + (t / UNIT_STREAM_CHANNELS) as u64 * self.bytes() + u64::from(i * self.len)
    }

    /// The ring's slots.
    pub fn slots(&self) -> u32 {
        self.at.l1_span / self.len
    }

    /// Where entry `i` lands.
    pub fn slot(&self, i: u32) -> u32 {
        self.at.l1 + (i % self.slots()) * self.len
    }

    /// The bytes each channel must hold from the base: its stacked shares.
    pub fn extent(&self) -> u64 {
        self.units.div_ceil(UNIT_STREAM_CHANNELS) as u64 * self.bytes()
    }

    /// The entries whose slots no later entry of the list overwrites: what a check reads back.
    pub fn last(&self) -> std::ops::Range<u32> {
        self.entries.saturating_sub(self.slots())..self.entries
    }

    /// Unit `t`'s reads, `channels` the card's usable channel numbers in order (eight).
    pub fn reads(&self, t: usize, channels: &[u8]) -> Vec<[u32; 8]> {
        assert_eq!(
            channels.len(),
            UNIT_STREAM_CHANNELS,
            "the layout deals over eight channels"
        );
        let ch = u32::from(channels[self.channel(t)]);
        (0..self.entries)
            .map(|i| {
                [
                    tt_isa::dm::op::READ,
                    ch,
                    i % 3,
                    self.offset(t, i) as u32,
                    self.slot(i),
                    self.len,
                    0,
                    0,
                ]
            })
            .collect()
    }
}

#[cfg(feature = "silicon")]
pub use silicon::*;

#[cfg(feature = "silicon")]
mod silicon {
    use super::*;
    use crate::backend::{open_card, scrub};
    use crate::harness::Dev;
    use tt_device::telemetry::TelemetryTable;
    use tt_device::tlb::WindowKind;
    use tt_isa::noc::{Noc0, NocCoord};
    use tt_ttsim::fork_scope;

    /// One card (`TT_SILICON_DEVICE`, default 0), opened and scrubbed after, in
    /// a child process so a panic cannot leave the parent holding it.
    pub fn on_card(f: impl FnOnce(&mut Dev<'_>)) {
        let card = crate::backend::device_index();
        if let Err(e) = fork_scope(|| {
            let mut d = open_card(card);
            f(&mut d);
            scrub(&mut d);
        }) {
            panic!("{e}");
        }
    }

    /// Both cards, for the Ethernet benchmarks.
    pub fn with_cards(f: impl FnOnce(&mut Dev<'_>, &mut Dev<'_>)) {
        if let Err(e) = fork_scope(|| {
            let mut a = open_card(0);
            let mut b = open_card(1);
            f(&mut a, &mut b);
            scrub(&mut a);
            scrub(&mut b);
        }) {
            panic!("{e}");
        }
    }

    impl Conditions {
        /// Read the chip's clocks and memory from its ARC, and time `tile`'s
        /// counter against the host over 100 ms.
        pub fn measure(d: &mut Dev<'_>, card: u16, tile: NocCoord<Noc0>) -> Conditions {
            use tt_isa::arc::tag;
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let table = TelemetryTable::read(d, &w).unwrap();
            let mut read = |t| table.read_tag(d, &w, t).unwrap();
            let aiclk_mhz = read(tag::AICLK);
            let gddr_mts = read(tag::GDDR_SPEED);
            let gddr_channels = read(tag::ENABLED_GDDR).map(u32::count_ones);
            // Bracketed by host reads either side, so the PCIe round trip is
            // in both ends and cancels.
            let over = Duration::from_millis(100);
            let c0 = d.wall_clock(&w, tile).unwrap();
            let h0 = std::time::Instant::now();
            std::thread::sleep(over);
            let c1 = d.wall_clock(&w, tile).unwrap();
            let host_us = h0.elapsed().as_secs_f64() * 1e6;
            Conditions {
                card,
                aiclk_mhz,
                counter_mhz: (c1 - c0) as f64 / host_us,
                gddr_mts,
                gddr_channels,
                sha: git_sha(),
                release: !cfg!(debug_assertions),
            }
        }
    }
}

/// The cabled pairs between two cards on silicon, waiting up to `timeout` for
/// at least `want` of them to be up rather than failing at once: a link's base
/// firmware can be down for a moment, or for good after a fault (run
/// `1795965092`: X 3 down after an E1 ran on NoC #0, until a card reset). Each
/// attempt and the tiles' port states are printed; past the timeout, the panic
/// names the links that are up and says to reset the cards.
pub fn wait_for_links<T: tt_device::Transport, U: tt_device::Transport>(
    a: &mut tt_device::Device<T>,
    wa: &tt_device::Window,
    b: &mut tt_device::Device<U>,
    wb: &tt_device::Window,
    want: usize,
    timeout: std::time::Duration,
) -> Vec<tt_kernels::link::Link> {
    let (ga, gb) = (a.ethernet_grid(wa).unwrap(), b.ethernet_grid(wb).unwrap());
    let started = std::time::Instant::now();
    let mut attempts = 0u32;
    loop {
        attempts += 1;
        let links = tt_kernels::link::discover(a, wa, &ga, b, wb, &gb).unwrap();
        if links.len() >= want {
            if attempts > 1 {
                println!(
                    "MEASURE links: {} up after {attempts} attempts, {:?}",
                    links.len(),
                    started.elapsed()
                );
            }
            return links;
        }
        if started.elapsed() > timeout {
            let up: Vec<(u8, u8)> = links.iter().map(|l| (l.a.x(), l.b.x())).collect();
            panic!(
                "only {} of {want} links up after {timeout:?} ({up:?}, as (card 0 X, card 1 X)): \
                 a link that stays down needs both cards reset (`cargo xtask card-reset`)",
                links.len()
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_percentiles() {
        let s = Stats::of((1..=11).map(f64::from));
        assert_eq!((s.p10, s.median, s.p90, s.n), (2.0, 6.0, 10.0, 11));
        let one = Stats::of([3.0]);
        assert_eq!((one.p10, one.median, one.p90), (3.0, 3.0, 3.0));
    }

    #[test]
    fn peaks_from_conditions() {
        let c = Conditions {
            aiclk_mhz: Some(1350),
            counter_mhz: 1350.0,
            gddr_mts: Some(16000),
            gddr_channels: Some(8),
            ..Default::default()
        };
        assert!((c.noc_link().bytes_per_sec - 86.4e9).abs() < 1e6);
        assert!((c.gddr_channel().unwrap().bytes_per_sec - 64e9).abs() < 1e6);
        assert!((c.gddr_card().unwrap().bytes_per_sec - 512e9).abs() < 1e6);
        // 1350 bytes in one microsecond of a 1350 MHz counter.
        assert!((c.rate(1350.0, 1350.0) - 1.35e9).abs() < 1.0);
    }

    const AT: StreamRegion = StreamRegion {
        base: 64 << 20,
        l1: 0x2_0000,
        l1_span: 0x4_0000,
    };

    /// Each unit's share contiguous in its channel, the units on a channel stacked, the ring's
    /// last whole lap what a check reads.
    #[test]
    fn a_unit_stream_lays_each_share_in_one_channel() {
        let chans: Vec<u8> = (0..8).collect();
        // A column of `o` (64 BFP8 tiles) on 17 units, 16 KiB entries.
        let s = UnitStream::new(17, 73_728, 16_384, 0, AT).unwrap();
        assert_eq!((s.entries, s.bytes()), (5, 81_920));
        assert_eq!((s.channel(0), s.channel(9), s.channel(16)), (0, 1, 0));
        assert_eq!(s.extent(), 3 * 81_920);
        let r = s.reads(16, &chans);
        assert_eq!(r.len(), 5);
        for (i, e) in r.iter().enumerate() {
            let i = i as u32;
            assert_eq!(e[0], tt_isa::dm::op::READ);
            assert_eq!((e[1], e[2]), (0, i % 3));
            assert_eq!(
                u64::from(e[3]),
                AT.base + 2 * 81_920 + u64::from(i * 16_384)
            );
            assert_eq!((e[4], e[5]), (AT.l1 + i * 16_384, 16_384));
        }
        assert_eq!(s.last(), 0..5);
        // Tile-sized entries wrap the ring: only its last lap is checked.
        let t = UnitStream::new(1, 294_912, 1152, 5, AT).unwrap();
        assert_eq!((t.entries, t.slots(), t.channel(0)), (256, 227, 5));
        assert_eq!(t.last(), 29..256);
        assert_eq!(t.slot(227), AT.l1);
        assert_eq!(t.reads(0, &chans)[0][1], 5);
    }

    /// The configurations the meter cannot run as one list a unit, or check, are refused by name.
    #[test]
    fn a_unit_stream_refuses_what_it_cannot_run() {
        let refused = |r: Result<UnitStream, String>, what: &str| {
            let e = r.unwrap_err();
            assert!(e.contains(what), "{e}");
        };
        refused(UnitStream::new(0, 1024, 1024, 0, AT), "nothing to read");
        refused(UnitStream::new(1, 0, 1024, 0, AT), "nothing to read");
        refused(
            UnitStream::new(1, 4096, 1000, 0, AT),
            "a positive multiple of 64",
        );
        refused(
            UnitStream::new(1, 4096, 0, 0, AT),
            "a positive multiple of 64",
        );
        refused(
            UnitStream::new(1, 1 << 20, 0x8_0000, 0, AT),
            "larger than the",
        );
        refused(UnitStream::new(1, 4096, 1024, 8, AT), "a shift of 8");
        refused(UnitStream::new(1, 1 << 20, 1024, 0, AT), "a list holds 511");
        let high = StreamRegion {
            base: 0xFFF0_0000,
            ..AT
        };
        refused(
            UnitStream::new(8, 1 << 20, 65_536, 0, high),
            "32-bit offset",
        );
        // The largest list fits: 511 entries.
        assert_eq!(
            UnitStream::new(1, 511 * 1024, 1024, 0, AT).unwrap().entries,
            511
        );
    }
}
