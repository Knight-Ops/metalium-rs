//! `cargo xtask sim`: every test of the workspace on the simulator, many at a time.
//!
//! `cargo test` runs one test binary after another, and each on its own uses few cores for long: a full
//! run lasts as long as all of them together. Here each test has a process of its own, as the simulator is
//! a once-per-process singleton, and as many run as there are processors.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::cli::{Args, Command};
use crate::pin;
use crate::testrun::pool::{read_times, slowest, slowest_first, write_times, Pool, Ran};
use crate::testrun::{build, list_all, targets, Selected, Verdict};
use crate::util::{unix_secs, workspace_root};

pub const COMMAND: Command = Command {
    name: "sim",
    takes: 0..=0,
    valued: &["--filter", "--package", "--jobs", "--timeout-secs"],
    bare: &["--release", "--list"],
    help: Some(USAGE),
};

const USAGE: &str = "\
usage: cargo xtask sim [options]

  Builds the workspace's tests and runs them on the simulator, one test per
  process, many at a time, the slowest of the last run first. The same tests as
  `cargo test --workspace` but for the documentation's (`cargo test --doc
  --workspace`). It always runs all it selects, then prints the failures with the
  end of what each said, and fails if there is one. Needs `cargo xtask
  fetch-ttsim`; touches no card.

  --filter S            run only tests whose `binary::test` name contains S;
                        repeatable. S selects from the binaries whose name
                        contains its part before `::` (only those are built); S
                        whose part names no integration test selects from all
  --package P           build and run only this package; repeatable
  --jobs N              tests at a time (default: the CPU count)
  --timeout-secs N      per-test wall-clock limit (default 1800)
  --release             build optimised, which also leaves out the debug assertions
  --list                print the selection and exit";

/// Tests that take over half a minute, with about how many seconds, for the order of a tree's first run:
/// one of them started last would run on alone. Later runs go by the times of the last. An entry only
/// orders: a slow test that is missing here, or a test that is gone, costs time and nothing else.
const SLOW: &[(&str, f64)] = &[];

struct Opts {
    filters: Vec<String>,
    packages: Vec<String>,
    jobs: usize,
    timeout: Duration,
    release: bool,
    list_only: bool,
}

fn parse(args: &Args) -> Result<Opts, String> {
    let positive = |name: &str| match args.number::<usize>(name)? {
        Some(0) => Err(args.wrong(&format!("{name} 0: expected a positive number"))),
        n => Ok(n),
    };
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    Ok(Opts {
        filters: args.all("--filter").map(String::from).collect(),
        packages: args.all("--package").map(String::from).collect(),
        jobs: positive("--jobs")?.unwrap_or(cpus),
        timeout: Duration::from_secs(positive("--timeout-secs")?.unwrap_or(1800) as u64),
        release: args.has("--release"),
        list_only: args.has("--list"),
    })
}

/// The simulator's library is in `vendor/`, or every test that needs it fails for the same reason.
pub fn ttsim_is_fetched(root: &Path) -> Result<(), String> {
    let sim = format!("vendor/{}", pin::ttsim_single_chip_filename());
    if root.join(&sim).exists() {
        return Ok(());
    }
    Err(format!("{sim} is missing: run `cargo xtask fetch-ttsim`."))
}

pub fn run(args: &Args) -> Result<(), String> {
    let o = parse(args)?;
    let root = workspace_root();
    ttsim_is_fetched(&root)?;
    let selection = selection(&o, &root)?;
    if o.list_only {
        for s in &selection {
            println!("{}", s.full);
        }
        return Ok(());
    }

    let kept = root.join("target/sim");
    let dir = kept.join(unix_secs().to_string());
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    println!(
        "{} tests, {} at a time; outputs in {}",
        selection.len(),
        o.jobs,
        dir.display()
    );
    let times_path = kept.join(if o.release {
        "times-release.tsv"
    } else {
        "times.tsv"
    });
    let mut times: BTreeMap<_, _> = SLOW
        .iter()
        .map(|&(t, secs)| (t.to_string(), secs))
        .collect();
    times.extend(read_times(&times_path));
    let started = Instant::now();
    let ran = Pool {
        jobs: o.jobs,
        env: env(&o),
        limit: &|_| o.timeout,
        out_dir: &dir,
        log: None,
        tell_failures: true,
    }
    .run(&selection, &slowest_first(&selection, &times));
    write_times(&times_path, ran.iter().map(|r| (r.full.as_str(), r.secs)));
    print!("{}", summary(&ran, started.elapsed()));
    if ran.iter().all(|r| r.verdict == Verdict::Pass) {
        Ok(())
    } else {
        Err("the simulator suite failed".into())
    }
}

/// Build what `o` asks for and list its tests.
fn selection(o: &Opts, root: &Path) -> Result<Vec<Selected>, String> {
    let mut select: Vec<String> = Vec::new();
    for p in &o.packages {
        select.extend(["-p".into(), p.clone()]);
    }
    if o.packages.is_empty() {
        select.push("--workspace".into());
    }
    for t in targets(root, &crates(o, root)?, &o.filters)
        .iter()
        .flatten()
    {
        select.extend(["--test".into(), t.clone()]);
    }
    let binaries = build(root, o.release, &select)?;
    let mut tests = Vec::new();
    for (b, names) in binaries.iter().zip(list_all(&binaries, false)?) {
        tests.extend(names.into_iter().map(|test| Selected::new(b, test)));
    }
    for f in &o.filters {
        if !tests.iter().any(|t| t.full.contains(f.as_str())) {
            return Err(format!("no test matches the filter {f:?}"));
        }
    }
    if !o.filters.is_empty() {
        tests.retain(|t| o.filters.iter().any(|f| t.full.contains(f.as_str())));
    }
    if tests.is_empty() {
        return Err("no tests selected".into());
    }
    Ok(tests)
}

/// The crates whose integration tests a filter can name: those selected but for Burn's own, which
/// `cargo xtask conformance` builds and runs.
fn crates(o: &Opts, root: &Path) -> Result<Vec<String>, String> {
    if !o.packages.is_empty() {
        return Ok(o.packages.clone());
    }
    let dir = root.join("crates");
    let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(entries
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|c| c != "burn-tt-conformance")
        .collect())
}

fn env(o: &Opts) -> Vec<(&'static str, String)> {
    // A forked child that hangs ends a little before its test does (`tt_ttsim::fork_scope`), and says so.
    let child = o.timeout.as_secs().saturating_sub(30).max(1);
    vec![("TT_FORK_TIMEOUT_SECS", child.to_string())]
}

/// The counts, the slowest, and each failure with the end of what it said.
fn summary(ran: &[Ran], elapsed: Duration) -> String {
    const LINES: usize = 25;
    let failed: Vec<&Ran> = ran.iter().filter(|r| r.verdict != Verdict::Pass).collect();
    let mut s = String::new();
    for r in &failed {
        let said = std::fs::read(&r.out).unwrap_or_default();
        let said = String::from_utf8_lossy(&said);
        let lines: Vec<&str> = said.lines().collect();
        s += &format!(
            "\n---- {} {}, the end of {}\n",
            r.full,
            r.verdict,
            r.out.display()
        );
        for l in &lines[lines.len().saturating_sub(LINES)..] {
            s += &format!("{l}\n");
        }
    }
    s += "\nslowest:\n";
    for r in slowest(ran, 10) {
        s += &format!("  {:>7.1}s  {}\n", r.secs, r.full);
    }
    s += &format!(
        "\n{} run, {} passed, {} failed in {:.0} s\n",
        ran.len(),
        ran.len() - failed.len(),
        failed.len(),
        elapsed.as_secs_f64()
    );
    for r in &failed {
        s += &format!("  {} {}\n", r.verdict, r.full);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(line: &str) -> Result<Opts, String> {
        parse(&COMMAND.parse(line.split_whitespace().map(String::from))?)
    }

    #[test]
    fn options_become_the_run_they_ask_for() {
        let o = opts("--filter a --filter b --package p --jobs 3 --timeout-secs 90").unwrap();
        assert_eq!(o.filters, ["a", "b"]);
        assert_eq!(o.packages, ["p"]);
        assert_eq!((o.jobs, o.timeout.as_secs()), (3, 90));
        assert_eq!(env(&o), [("TT_FORK_TIMEOUT_SECS", "60".to_string())]);
        // 0 would let a child wait for ever.
        let o = opts("--timeout-secs 5").unwrap();
        assert_eq!(env(&o)[0].1, "1");
        assert!(opts("--jobs 0").is_err());
        assert!(opts("--device 0").is_err(), "no card's option");
    }

    /// The binary of a test in [`SLOW`] is there, so that a renamed one does not stay listed.
    #[test]
    fn the_slow_tests_binaries_exist() {
        let tests = workspace_root().join("crates/tt-tests/tests");
        for (test, _) in SLOW {
            let bin = test.split("::").next().unwrap();
            assert!(
                tests.join(format!("{bin}.rs")).exists(),
                "{test}: no such test binary"
            );
        }
    }

    #[test]
    fn a_failure_is_shown_with_the_end_of_what_it_said() {
        let out = std::env::temp_dir().join(format!("xtask-sim-{}.txt", std::process::id()));
        let said: String = (0..100).map(|i| format!("line {i}\n")).collect();
        std::fs::write(&out, said).unwrap();
        let ran = |full: &str, verdict, secs| Ran {
            full: full.into(),
            verdict,
            secs,
            out: out.clone(),
        };
        let s = summary(
            &[
                ran("a::quick", Verdict::Pass, 1.0),
                ran("a::slow", Verdict::Timeout, 9.0),
            ],
            Duration::from_secs(9),
        );
        std::fs::remove_file(&out).unwrap();
        assert!(s.contains("line 99\n") && !s.contains("line 50\n"), "{s}");
        assert!(
            s.contains("2 run, 1 passed, 1 failed in 9 s\n  TIMEOUT a::slow\n"),
            "{s}"
        );
        let at = |what: &str| s.find(what).unwrap();
        assert!(at("9.0s  a::slow") < at("1.0s  a::quick"), "{s}");
    }
}
