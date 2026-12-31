//! `cargo xtask silicon`: run the silicon suite one test per process, with a log
//! that survives the host dying.
//!
//! What each rule in here prevents has happened
//! (`docs/learnings/silicon-operating-notes.md`):
//!
//! * **One test per process, one thread.** All gates share one physical card, and
//!   window allocation is global card state. Running them one at a time is also
//!   what identified the failing access when the host went down — the output of a
//!   whole-suite run died with the session.
//! * **A log `fsync`'d after every line, carrying `boot_id`.** A hard kill loses
//!   the journal's last minutes and unflushed file data, so the last `START` line
//!   without a matching `END` names the test that took the machine down, and a
//!   changed `boot_id` on the next run makes a reboot evidence rather than
//!   inference.
//! * **Stop at the first failure** unless told otherwise. A failing silicon gate
//!   may have left the card in a state the next gate should not inherit.
//!
//! The test binaries are built once and run directly, not through `cargo test`,
//! so a run does not rebuild between tests and the per-test timeout measures the
//! test rather than cargo.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::cli::{Args, Command};
use crate::testrun::pool::{read_times, write_times};
use crate::testrun::{build, list_all, run_one, targets, Built, Selected, Verdict};
use crate::util::{unix_secs, workspace_root};

mod bench;
mod lock;
mod log;
mod long;
mod reset;
mod smoke;
mod split;

pub use bench::{bench, COMMAND as BENCH_COMMAND};
pub(crate) use lock::CardLock;
pub(crate) use log::{boot_id, claim_stamp, Log};
use long::LONG;
pub use reset::{card_reset, COMMAND as RESET_COMMAND};
pub use smoke::SMOKE;
use split::Dealt;

struct Opts {
    devices: Vec<u16>,
    filters: Vec<String>,
    include_ignored: bool,
    keep_going: bool,
    list_only: bool,
    release: bool,
    /// Extra `tt-tests` features for the build, beyond `silicon`.
    features: Vec<String>,
    timeout: Duration,
    /// `--timeout-secs` was given: it holds for every test, [`LONG`] included.
    timeout_given: bool,
    /// Run each test in burn-tt's profile mode (`TT_PROFILE`), each into a directory of its own.
    profile: bool,
    /// `--device all` was given.
    device_all: bool,
    /// `--split`: the selection's tests of one card dealt over both, those of both after them.
    split: bool,
    /// `--dry-run`: select and check against the card lock, then stop before any card is touched.
    dry_run: bool,
}

/// What the runner takes, as `silicon` or with [`mod@bench`]'s preset.
const fn command(name: &'static str, help: &'static str) -> Command {
    Command {
        name,
        takes: 0..=0,
        valued: &["--device", "--filter", "--timeout-secs", "--feature"],
        bare: &[
            "--smoke",
            "--split",
            "--include-ignored",
            "--keep-going",
            "--release",
            "--profile",
            "--dry-run",
            "--list",
        ],
        help: Some(help),
    }
}

pub const COMMAND: Command = command("silicon", USAGE);

fn parse(args: &Args) -> Result<Opts, String> {
    let split = args.has("--split");
    for other in ["--device", "--profile"] {
        if split && args.has(other) {
            return Err(args.wrong(&format!("--split uses both cards at once: no {other}")));
        }
    }
    let device = args.get("--device").unwrap_or("0");
    let device_all = device == "all";
    let timeout = args.number("--timeout-secs")?;
    let profile = args.has("--profile");
    let mut filters: Vec<String> = args.all("--filter").map(String::from).collect();
    if args.has("--smoke") {
        filters.extend(SMOKE.iter().map(std::string::ToString::to_string));
    }
    let mut features: Vec<String> = args.all("--feature").map(String::from).collect();
    if profile {
        // The profile mode needs firmware that can stamp (`tt-tests`'s `profile`).
        features.push("profile".to_string());
    }
    Ok(Opts {
        devices: if split {
            split::CARDS.to_vec()
        } else if device_all {
            all_devices()?
        } else {
            vec![device.parse().map_err(|_| {
                args.wrong(&format!("--device {device}: expected a number or `all`"))
            })?]
        },
        filters,
        include_ignored: args.has("--include-ignored"),
        keep_going: args.has("--keep-going"),
        list_only: args.has("--list"),
        release: args.has("--release"),
        features,
        timeout: Duration::from_secs(timeout.unwrap_or(120)),
        timeout_given: timeout.is_some(),
        profile,
        device_all,
        split,
        dry_run: args.has("--dry-run"),
    })
}

const USAGE: &str = "\
usage: cargo xtask silicon [options]

  Runs only under the shared hosts' card lock (tt-lock.sh 0|1|all, which sets
  TT_LOCK_CARD); a listing (--list) needs none. Under a single card's lock it
  refuses another --device, --device all, a TT_TOPOLOGY naming another card, and
  any selected test that opens both cards (by its binary or name: mesh, two
  cards, Ethernet, tensor- and data-parallel); `cargo xtask card-reset` resets
  only the lock's cards.

  --device N|all        which /dev/tenstorrent/N to run against (default 0);
                        `all` runs the whole selection on each card in turn
  --filter S            run only tests whose `gate::test` name contains S;
                        repeatable, and the selection runs in filter order. S
                        selects from the gates (files of tests/, or of a folder
                        of gates there) whose name contains its part before
                        `::`, and only their binaries are built; S whose part
                        names no gate selects from all of them
  --smoke               the everyday smoke test: burn-tt against burn-flex,
                        from single ops up to the reduced training runs
                        (adds the filters in `SMOKE`, after any given)
  --split               over cards 0 and 1 at once: each takes the next test that
                        needs one card as soon as it is free, the longest first
                        (Burn's own stay on card 0), and the tests that open both
                        run last, alone. Needs the lock of both (tt-lock.sh all);
                        --list shows where each test runs
  --include-ignored     also run #[ignore] tests (the exploratory probes)
  --keep-going          do not stop at the first failure
  --timeout-secs N      per-test wall-clock limit (default 120; the few gates listed
                        in `LONG` get at least theirs unless this is given)
  --feature NAME        also build `tt-tests` with this feature (repeatable): the opt-in
                        experiment `ttinsn-experiment`
  --release             build the suite optimised; every timing worth quoting
                        comes from this, since the dev build is not a baseline
  --profile             run each test in burn-tt's profile mode (`TT_PROFILE`): where the
                        device's and the host's time goes, by Burn op, eager and traced,
                        written to target/silicon/profile/<stamp>/<test>/chip<N>/
  --dry-run             build and select, check the card lock covers the job,
                        and stop before any card is touched
  --list                print the selection and exit without touching a card";

/// Every card the driver has enumerated.
fn all_devices() -> Result<Vec<u16>, String> {
    let mut v: Vec<u16> = std::fs::read_dir("/dev/tenstorrent")
        .map_err(|e| format!("/dev/tenstorrent: {e}"))?
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    v.sort();
    if v.is_empty() {
        return Err("no cards under /dev/tenstorrent".into());
    }
    Ok(v)
}

pub fn run(args: &Args) -> Result<(), String> {
    let o = parse(args)?;
    let Some((_, results)) = run_opts(&o)? else {
        return Ok(());
    };
    if results.iter().all(|r| r.verdict == Verdict::Pass) {
        Ok(())
    } else {
        Err("silicon suite failed".into())
    }
}

/// What `cargo xtask bench` runs by default, in order: device-timed memory,
/// the core path, the Ethernet counter's own gate, then Ethernet -- which
/// needs that gate to have passed -- and the host link last.
pub const BENCH: &[&str] = &[
    "silicon_bench_memory::",
    "silicon_bench_path::",
    "silicon_eth_clock::",
    "silicon_bench_eth::",
    // F2: a hop and a two-card exchange driven by the E1s (`docs/guide/multi-card.md`).
    "silicon_bench_eth_hop::",
    "silicon_bench_mesh_exchange::",
    "silicon_perf::pcie_l1",
    "silicon_perf::pcie_dram",
    // `tt-mnist`'s training as the binary runs it (MNIST at both sizes, the transformer), beside
    // burn-flex, for the scoreboard's rows.
    "bench_training::",
];

/// A test that was run.
struct Finished {
    dev: u16,
    /// `binary::path::name`.
    test: String,
    verdict: Verdict,
    /// What it printed.
    secs: f64,
    out: PathBuf,
}

/// Build, select and run what `o` asks for: the run's stamp and its tests, or None if `o` only lists or checks.
fn run_opts(o: &Opts) -> Result<Option<(u64, Vec<Finished>)>, String> {
    let root = workspace_root();
    // Refuse a job its card lock does not cover before building anything (a listing needs no lock).
    let lock = CardLock::from_env();
    if !o.list_only {
        if o.split {
            lock.covers_split()?;
        } else {
            lock.covers(&o.devices, o.device_all)?;
        }
    }
    let binaries = build(
        &root,
        o.release,
        &select(&o.features, targets(&root, &CRATES, &o.filters).as_deref()),
    )?;
    let mut tests = Vec::new();
    for (b, names) in binaries.iter().zip(list_all(&binaries, o.include_ignored)?) {
        tests.extend(names.into_iter().map(|test| Selected::new(b, test)));
    }
    let selection = in_filter_order(tests, &o.filters)?;
    let dir = root.join("target/silicon");
    let where_each = || Dealt::of(&selection, &read_times(&dir.join(TIMES))).listing();
    if o.list_only {
        if o.split {
            print!("{}", where_each());
        } else {
            for s in &selection {
                println!("{}", s.full);
            }
        }
        return Ok(None);
    }

    lock.covers_tests(&selection)?;
    if o.dry_run {
        if o.split {
            print!("{}", where_each());
        } else {
            for s in &selection {
                println!("would run on {:?}: {}", o.devices, s.full);
            }
        }
        println!(
            "dry run: the card lock (TT_LOCK_CARD={}) covers the job",
            lock.held.as_deref().unwrap_or("-")
        );
        return Ok(None);
    }
    preflight(&o.devices)?;

    let (stamp, results) = run_selection(o, &selection, &dir)?;
    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.verdict != Verdict::Pass)
        .collect();
    println!(
        "\n{} run, {} passed, {} failed",
        results.len(),
        results.len() - failures.len(),
        failures.len()
    );
    for r in &failures {
        println!(
            "  dev{} {} {}\n    output: {}",
            r.dev,
            r.verdict,
            r.test,
            r.out.display()
        );
    }
    if let Some(said) = left_out(o, &selection, &results)? {
        println!("{said}");
    }
    Ok(Some((stamp, results)))
}

/// What to say of the selected tests that did not run, on any card: those after a failure that ended the run, and Burn's own
/// where card 0 is not among the run's. Any other is the runner's fault, and an error that names them.
fn left_out(
    o: &Opts,
    selection: &[Selected],
    results: &[Finished],
) -> Result<Option<String>, String> {
    let ran: BTreeSet<&str> = results.iter().map(|r| r.test.as_str()).collect();
    let left: Vec<&Selected> = selection
        .iter()
        .filter(|s| !ran.contains(s.full.as_str()))
        .collect();
    let n = left.len();
    if n == 0 {
        return Ok(None);
    }
    if !o.keep_going && results.iter().any(|r| r.verdict != Verdict::Pass) {
        return Ok(Some(format!(
            "{n} selected tests not run: a failure ended the run"
        )));
    }
    if !o.devices.contains(&0) && left.iter().all(|s| card0_only(&s.bin)) {
        return Ok(Some(format!(
            "{n} selected tests LEFT OUT: Burn's own run on card 0 only (--device 0, or --split)"
        )));
    }
    let names: Vec<&str> = left.iter().map(|s| s.full.as_str()).collect();
    Err(format!("{n} selected tests did not run: {names:?}"))
}

/// The tests that `filters` select, all without one. The filters' order is the order they run in, so a caller can have
/// the riskier group gate the next one.
fn in_filter_order(tests: Vec<Selected>, filters: &[String]) -> Result<Vec<Selected>, String> {
    // A filter that matches nothing is a typo or a renamed test, and with `--smoke` a stale
    // preset entry; either way, say so rather than run less.
    let unmatched: Vec<&String> = filters
        .iter()
        .filter(|f| !tests.iter().any(|s| s.full.contains(f.as_str())))
        .collect();
    if !unmatched.is_empty() {
        return Err(format!("no test matches the filter(s) {unmatched:?}"));
    }
    if tests.is_empty() {
        return Err("no tests selected".into());
    }
    if filters.is_empty() {
        return Ok(tests);
    }
    let mut ordered: Vec<Selected> = Vec::new();
    for f in filters {
        for s in &tests {
            if s.full.contains(f.as_str()) && !ordered.iter().any(|o| o.full == s.full) {
                ordered.push(s.clone());
            }
        }
    }
    Ok(ordered)
}

/// Run `selection` as `o` says, until a test fails unless `o` says to go on. The run's stamp is claimed in `dir`, which
/// gets its log and the tests' output.
fn run_selection(
    o: &Opts,
    selection: &[Selected],
    dir: &Path,
) -> Result<(u64, Vec<Finished>), String> {
    let run = Run::open(o, dir)?;
    let results = if o.split {
        Dealt::of(selection, &read_times(&dir.join(TIMES))).run(&run)?
    } else {
        run.in_turn(&o.devices, selection)?
    };
    // For a split run's order: as the everyday runs are, optimised and not profiled.
    if o.release && !o.profile {
        write_times(
            &dir.join(TIMES),
            results.iter().map(|r| (r.test.as_str(), r.secs)),
        );
    }
    Ok((run.stamp, results))
}

/// The tests' last times, in the runner's directory.
const TIMES: &str = "times.tsv";

/// A run that has begun: where it writes, and its log, which the tests of both cards share.
struct Run<'a> {
    o: &'a Opts,
    dir: &'a Path,
    stamp: u64,
    boot: String,
    log: Mutex<Log>,
}

impl<'a> Run<'a> {
    fn open(o: &'a Opts, dir: &'a Path) -> Result<Self, String> {
        std::fs::create_dir_all(dir.join("out")).map_err(|e| format!("{}: {e}", dir.display()))?;
        let stamp = claim_stamp(dir)?;
        let log_path = dir.join(format!("{stamp}.log"));
        let run = Run {
            o,
            dir,
            stamp,
            boot: boot_id(),
            log: Mutex::new(Log::open(&log_path)?),
        };
        println!("logging to {}", log_path.display());
        // A timing in the log is only comparable with one from the same profile.
        let profile = if o.release { "release" } else { "dev" };
        run.line(&format!("PROFILE {profile}"))?;
        Ok(run)
    }

    fn line(&self, what: &str) -> Result<(), String> {
        let mut log = self
            .log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        log.line(&format!("{} boot={} {what}", unix_secs(), self.boot))
    }

    /// Run `selection` on each of `devices` in turn.
    fn in_turn(&self, devices: &[u16], selection: &[Selected]) -> Result<Vec<Finished>, String> {
        let mut results = Vec::new();
        for &dev in devices {
            for s in selection {
                if dev != 0 && card0_only(&s.bin) {
                    println!("dev{dev} SKIP    {}: runs on card 0 only", s.full);
                    continue;
                }
                let finished = self.test(dev, s, &[])?;
                let failed = finished.verdict != Verdict::Pass;
                results.push(finished);
                if failed && !self.o.keep_going {
                    return Ok(results);
                }
            }
        }
        Ok(results)
    }

    /// Run one test on card `dev`, with `env` added to its environment.
    fn test(
        &self,
        dev: u16,
        s: &Selected,
        env: &[(&'static str, String)],
    ) -> Result<Finished, String> {
        let (Selected { full, bin, test }, stamp) = (s, self.stamp);
        self.line(&format!("dev={dev} START {full}"))?;
        let file = full.replace("::", "__");
        let out = self.dir.join("out");
        let out = out.join(format!("{stamp}-dev{dev}-{file}.txt"));
        let mut env = env.to_vec();
        env.push(("TT_SILICON_DEVICE", dev.to_string()));
        if self.o.profile {
            let at = self.dir.join("profile").join(stamp.to_string()).join(&file);
            println!("dev{dev} profile {}", at.display());
            env.push(("TT_PROFILE", at.display().to_string()));
        }
        let started = Instant::now();
        // `cargo test` runs a package's tests from its own directory.
        let verdict = run_one(&bin.exe, test, &bin.dir, &env, limit(self.o, full), &out)?;
        let secs = started.elapsed().as_secs_f64();
        self.line(&format!("dev={dev} END {full} {verdict} {secs:.2}s"))?;
        println!("dev{dev} {verdict:<7} {secs:>7.2}s  {full}");
        Ok(Finished {
            dev,
            test: full.clone(),
            verdict,
            secs,
            out,
        })
    }
}

/// The time test `full` has: the run's, or its own of [`LONG`] where that is longer and none was asked for. Twice that
/// where the other card's test shares the host.
fn limit(o: &Opts, full: &str) -> Duration {
    if o.timeout_given {
        return o.timeout;
    }
    let own = LONG.iter().find(|(name, _)| *name == full);
    let own = own.map_or(o.timeout, |&(_, secs)| {
        o.timeout.max(Duration::from_secs(secs))
    });
    own * if o.split { 2 } else { 1 }
}

/// The crates whose tests run on a card.
const CRATES: [&str; 3] = ["tt-tests", "burn-tt-conformance", "tt-mnist"];

/// The cargo selection for the silicon test binaries: `tt-tests` with its `silicon`
/// feature (and any experiment features the caller asked for), the Burn
/// conformance suite built for silicon too, whose smoke subset `SMOKE` lists, and
/// `tt-mnist`'s benchmarks; only the test binaries `targets` names, if it names any.
fn select(features: &[String], targets: Option<&[String]>) -> Vec<String> {
    let features: Vec<String> = std::iter::once("silicon".to_string())
        .chain(features.iter().cloned())
        .map(|f| format!("tt-tests/{f}"))
        .chain(std::iter::once("burn-tt-conformance/silicon".to_string()))
        .collect();
    let mut select: Vec<String> = vec![
        "-p".into(),
        "tt-tests".into(),
        "-p".into(),
        "burn-tt-conformance".into(),
        // Its training benchmarks (`crates/tt-mnist/tests/bench_training.rs`, ignored: run by
        // `cargo xtask bench`), which run the `tt-mnist` binary cargo builds beside them.
        "-p".into(),
        "tt-mnist".into(),
        "--features".into(),
        features.join(","),
    ];
    for t in targets.unwrap_or_default() {
        select.extend(["--test".into(), t.clone()]);
    }
    select
}

/// Binaries whose tests always run on card 0 (`TtDevice::default()`), whatever
/// `--device` says: running them on another card would test card 0 again.
fn card0_only(bin: &Built) -> bool {
    bin.dir.ends_with("burn-tt-conformance")
}

/// Refuse to start against a card that is not there, and say out loud whether the
/// ARC watchdog is armed.
pub(crate) fn preflight(devices: &[u16]) -> Result<(), String> {
    for d in devices {
        let p = format!("/dev/tenstorrent/{d}");
        if !Path::new(&p).exists() {
            return Err(format!("{p} does not exist"));
        }
    }
    let param = "/sys/module/tenstorrent/parameters/auto_reset_timeout";
    match std::fs::read_to_string(param).map(|v| v.trim().to_string()) {
        Ok(v) if v == "0" => {
            println!("auto_reset_timeout=0: a hung NoC wedges the card, not the host");
        }
        Ok(v) => println!(
            "note: auto_reset_timeout={v} -- the ARC watchdog is armed, so a hung NoC \
             resets the chip and drops the PCIe link"
        ),
        Err(e) => println!("note: cannot read {param} ({e})"),
    }
    Ok(())
}

#[cfg(test)]
mod lock_tests;

#[cfg(test)]
mod tests;
