//! `cargo xtask conformance`: Burn's own backend tests, run against `burn-tt`.
//!
//! The tests are upstream's (`vendor/burn-backend-tests`, `cargo xtask
//! fetch-burn-tests`), compiled by `crates/burn-tt-conformance`. This runs every
//! test in its own process, because the simulator is a once-per-process singleton
//! and one failed test must not poison the next, and compares the outcome with
//! `crates/burn-tt-conformance/expected-failures.toml`:
//!
//! * a test that fails and is not listed is a regression or a new finding;
//! * a test that passes and is listed is stale, so the list only shrinks;
//! * an entry whose test no longer exists is stale too;
//! * an entry in the `todo` category is untriaged.
//!
//! Every one of those fails the run. Passing is not the claim: matching the list
//! is, so the list is the record of what burn-tt does not do yet, with a reason.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::burn_tests;
use crate::cli::{Args, Command};
use crate::pin;
use crate::silicon::{boot_id, claim_stamp, preflight, CardLock, Log};
use crate::sim::ttsim_is_fetched;
use crate::testrun::pool::{read_times, slowest, slowest_first, write_times, Pool, Ran};
use crate::testrun::{build, list, Built, Selected, Verdict};
use crate::util::{unix_secs, workspace_root};

mod compared;
mod expected;

use compared::Compared;
use expected::{expected_path, read_expected, write_expected, Group};

pub const COMMAND: Command = Command {
    name: "conformance",
    takes: 0..=0,
    valued: &["--suite", "--filter", "--jobs", "--timeout-secs"],
    bare: &[
        "--fusion",
        "--exact",
        "--accurate",
        "--silicon",
        "--reference-flex",
        "--strict",
        "--release",
        "--update",
        "--list",
    ],
    help: Some(USAGE),
};

const USAGE: &str = "\
usage: cargo xtask conformance [options]

  Builds crates/burn-tt-conformance and runs Burn's own backend tests against
  burn-tt on the simulator, one test per process, then compares the outcome with
  crates/burn-tt-conformance/expected-failures.toml. Needs `cargo xtask
  fetch-burn-tests` and `cargo xtask fetch-ttsim`.

  --suite NAME          run only this test binary (`tensor`, `autodiff`,
                        `autodiff_checkpointing`, `tensor_f16`, `autodiff_f16`,
                        `tensor_bf16`, `autodiff_bf16`); repeatable. The two
                        bf16 binaries run only with --silicon or --reference-flex
                        (ttsim refuses the BF16 narrowing)
  --filter S            run only tests whose `binary::test` name contains S;
                        repeatable. A filtered run does not check for stale entries
  --fusion              run on Fusion<TtBackend> (expected-failures-fusion.toml)
  --exact               matmuls accumulate in exact F32, in k order, on the SFPU
                        (TT_EXACT_MATMUL=1, `burn_tt::MatmulMode::Exact`) rather
                        than on the Matrix Unit: expected-failures-exact.toml,
                        and `-fusion-exact` with --fusion
  --accurate            matmuls run as integer slices with shared exponents on the
                        Matrix Unit at LoFi (TT_ACCURATE_MATMUL=1,
                        `burn_tt::MatmulMode::Accurate`): expected-failures-accurate.toml,
                        and `-fusion-accurate` with --fusion. Not with --exact
  --silicon             run on card 0 instead of ttsim, under its lock or that of
                        both cards (tt-lock.sh 0|all): one test at a time (a
                        card takes one process), with the fsync'd log
                        target/silicon/<stamp>.log, against
                        expected-failures-silicon{-fusion}{-exact}{-accurate}.toml.
                        Does not need ttsim. Includes the bf16 suites
  --reference-flex      run the suite on burn-flex, on the host, instead of burn-tt:
                        the second implementation that tells a test a dtype cannot
                        pass from a burn-tt defect. Compares with no list; prints
                        the failures and exits 0
  --jobs N              processes at a time (default: the CPU count; 1 with --silicon)
  --timeout-secs N      per-test wall-clock limit (default 120; 600 with --silicon,
                        where the 300 to 500 LU tests take up to 355 s)
  --strict              TT_STRICT=1: a download or a staged matmul panics the test
  --release             build optimised; the simulator runs the same program
                        faster
  --update              rewrite the expected-failures file: drop entries that now
                        pass, and add new failures under a `todo` category to be
                        triaged by hand
  --list                print the selection and exit";

/// Which backend a conformance run drives. One lane, so the combinations the
/// flags used to allow (silicon and reference-flex together) are unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// burn-tt on ttsim, the default.
    Sim,
    /// burn-tt on a card.
    Silicon,
    /// burn-flex on the host, as the reference oracle.
    ReferenceFlex,
}

/// The matmul accumulation contract a conformance run uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Matmul {
    Default,
    Exact,
    Accurate,
}

struct Opts {
    suites: Vec<String>,
    filters: Vec<String>,
    fusion: bool,
    matmul: Matmul,
    jobs: usize,
    timeout: Duration,
    strict: bool,
    release: bool,
    update: bool,
    list_only: bool,
    lane: Lane,
}

/// Test binaries that need the BF16 narrowing (PACR mode `0x105`), which ttsim refuses
/// (`docs/learnings/ttsim-divergence.md`, "BF16 late narrowing"). burn-tt runs them on
/// silicon only; burn-flex runs them anywhere.
const SILICON_ONLY_SUITES: &[&str] = &["tensor_bf16", "autodiff_bf16"];

fn parse(args: &Args) -> Result<Opts, String> {
    let positive = |name: &str| {
        args.number::<usize>(name).and_then(|n| match n {
            Some(0) => Err(args.wrong(&format!("{name} 0: expected a positive number"))),
            n => Ok(n),
        })
    };
    let (jobs, timeout) = (positive("--jobs")?, positive("--timeout-secs")?);
    let (fusion, update) = (args.has("--fusion"), args.has("--update"));
    let matmul = match (args.has("--exact"), args.has("--accurate")) {
        (true, true) => {
            return Err(args.wrong("--exact and --accurate are two matmul modes: choose one"))
        }
        (true, false) => Matmul::Exact,
        (false, true) => Matmul::Accurate,
        (false, false) => Matmul::Default,
    };
    let lane =
        match (args.has("--silicon"), args.has("--reference-flex")) {
            (true, true) => return Err(args.wrong(
                "--silicon runs burn-tt on the card and --reference-flex runs burn-flex on the \
                 host: choose one",
            )),
            (true, false) => Lane::Silicon,
            (false, true) => Lane::ReferenceFlex,
            (false, false) => Lane::Sim,
        };
    if lane == Lane::ReferenceFlex && (fusion || matmul != Matmul::Default || update) {
        return Err(args.wrong(
            "--reference-flex takes no burn-tt profile and keeps no list: not with --fusion, \
             --exact, --accurate or --update",
        ));
    }
    if lane == Lane::Silicon && jobs.is_some_and(|n| n != 1) {
        return Err(args.wrong("--silicon runs one test at a time: a card takes one process"));
    }
    let (default_jobs, default_secs) = match lane {
        Lane::Silicon => (1, 600),
        _ => (
            std::thread::available_parallelism().map_or(4, std::num::NonZero::get),
            120,
        ),
    };
    Ok(Opts {
        suites: args.all("--suite").map(String::from).collect(),
        filters: args.all("--filter").map(String::from).collect(),
        fusion,
        matmul,
        jobs: jobs.unwrap_or(default_jobs),
        timeout: Duration::from_secs(timeout.unwrap_or(default_secs) as u64),
        strict: args.has("--strict"),
        release: args.has("--release"),
        update,
        list_only: args.has("--list"),
        lane,
    })
}

/// Refuse a run on the card that `lock` does not cover: every test runs on card 0, whatever its name
/// says. The other lanes, and a listing, touch no card.
fn check_lock(o: &Opts, lock: &CardLock) -> Result<(), String> {
    if o.lane != Lane::Silicon || o.list_only {
        return Ok(());
    }
    lock.covers(&[0], false)
        .map_err(|e| format!("conformance --silicon runs on card 0: {e}"))
}

pub fn run(args: &Args) -> Result<(), String> {
    let o = parse(args)?;
    check_lock(&o, &CardLock::from_env())?;
    let root = workspace_root();
    check_inputs(&o, &root)?;
    let features = features(&o);
    let binaries = binaries(&o, &root, &features)?;
    let (selection, every) = select(&o, &binaries)?;
    if o.list_only {
        for s in &selection {
            println!("{}", s.full);
        }
        return Ok(());
    }

    // Preflight only now: `--list` above never touches a card.
    if o.lane == Lane::Silicon {
        preflight(&[0])?;
    }
    let expected_file = expected_path(&o);
    let groups = read_expected(&expected_file)?;
    let (stamp, log) = claim_run(&o, &root)?;
    let dir = root.join("target/conformance").join(stamp.to_string());
    fs::create_dir_all(dir.join("out")).map_err(|e| format!("{}: {e}", dir.display()))?;
    println!(
        "{} tests, {} at a time; outputs in {}",
        selection.len(),
        o.jobs,
        dir.display()
    );
    if o.lane == Lane::Silicon {
        println!(
            "silicon run {stamp}, logging to {}",
            silicon_log(&root, stamp).display()
        );
    }

    // The previous run of this lane's times put its slowest tests (the timeouts above
    // all) first, so they overlap the rest rather than leaving a tail.
    let times_path = root
        .join("target/conformance")
        .join(format!("times-{}.tsv", lane_name(&o, &features)));
    let order = slowest_first(&selection, &read_times(&times_path));
    let started = Instant::now();
    let limits = limits(&groups, o.timeout);
    let ran = Pool {
        jobs: o.jobs,
        env: env(&o),
        limit: &|full| limits.get(full).copied().unwrap_or(o.timeout),
        out_dir: &dir.join("out"),
        log: log.as_ref(),
        tell_failures: false,
    }
    .run(&selection, &order);
    let elapsed = started.elapsed();
    write_times(&times_path, ran.iter().map(|r| (r.full.as_str(), r.secs)));
    for r in slowest(&ran, 1) {
        println!("slowest: {:.1}s {}", r.secs, r.full);
    }

    if o.lane == Lane::ReferenceFlex {
        let summary = reference_summary(&ran);
        print!("{summary}");
        let _ = fs::write(dir.join("summary.txt"), &summary);
        println!("summary: {}", dir.join("summary.txt").display());
        return Ok(());
    }
    if o.lane == Lane::Silicon {
        println!("silicon run {stamp}");
    }
    let compared = Compared::of(&groups, &ran, &binaries, &every);
    let summary = compared.summary(elapsed);
    print!("{summary}");
    let _ = fs::write(dir.join("summary.txt"), &summary);
    if o.update {
        write_expected(&expected_file, &compared.updated(&groups))?;
        println!("rewrote {}", expected_file.display());
        return Ok(());
    }
    if compared.matches() {
        Ok(())
    } else {
        Err("the run does not match the expected-failures file".into())
    }
}

/// Refuse a run whose pinned inputs are missing or not the pinned ones, or a suite its lane cannot run.
fn check_inputs(o: &Opts, root: &Path) -> Result<(), String> {
    let vendored = burn_tests::vendored_root();
    let got = burn_tests::digest(&vendored.join("tests")).map_err(|e| {
        format!("{e}\nThe Burn test suite is not in vendor/: run `cargo xtask fetch-burn-tests`.")
    })?;
    if got != pin::BURN_TESTS_CONTENT_SHA256 {
        return Err(format!(
            "{} hashes {got}, not the pinned {}. Run `cargo xtask fetch-burn-tests --force`.",
            vendored.display(),
            pin::BURN_TESTS_CONTENT_SHA256
        ));
    }
    if o.lane != Lane::Sim {
        return Ok(());
    }
    ttsim_is_fetched(root)?;
    if let Some(s) = o
        .suites
        .iter()
        .find(|s| SILICON_ONLY_SUITES.contains(&s.as_str()))
    {
        return Err(format!(
            "`{s}` needs the BF16 narrowing (PACR mode 0x105), which ttsim refuses \
             (docs/learnings/ttsim-divergence.md, \"BF16 late narrowing\"): \
             run it with `--silicon`, or on burn-flex with `--reference-flex`"
        ));
    }
    Ok(())
}

/// The features `burn-tt-conformance` is built with, which name the backend.
fn features(o: &Opts) -> Vec<&'static str> {
    let mut features = vec![match o.lane {
        Lane::Silicon => "burn-tt-conformance/silicon",
        Lane::ReferenceFlex => "burn-tt-conformance/reference-flex",
        Lane::Sim => "burn-tt-conformance/run",
    }];
    if o.fusion {
        features.push("burn-tt-conformance/fusion");
    }
    features
}

/// What every test's environment gets.
fn env(o: &Opts) -> Vec<(&'static str, String)> {
    let mut env = vec!["TT_REPORT"];
    if o.strict {
        env.push("TT_STRICT");
    }
    match o.matmul {
        Matmul::Default => {}
        Matmul::Exact => env.push("TT_EXACT_MATMUL"),
        Matmul::Accurate => env.push("TT_ACCURATE_MATMUL"),
    }
    env.into_iter().map(|name| (name, "1".into())).collect()
}

/// What this lane's times are kept under.
fn lane_name(o: &Opts, features: &[&str]) -> String {
    let matmul = match o.matmul {
        Matmul::Default => "",
        Matmul::Exact => "+exact",
        Matmul::Accurate => "+accurate",
    };
    format!("{}{matmul}", features.join("+").replace('/', "_"))
}

/// Build the suites asked for, or all this lane runs.
fn binaries(o: &Opts, root: &Path, features: &[&str]) -> Result<Vec<Built>, String> {
    let select = [
        "-p",
        "burn-tt-conformance",
        "--features",
        &features.join(","),
    ]
    .map(String::from);
    let binaries: Vec<Built> = build(root, o.release, &select)?
        .into_iter()
        .filter(|b| o.suites.is_empty() || o.suites.contains(&b.name))
        // The default selection is the ttsim lane: the BF16 binaries wait for silicon.
        .filter(|b| o.lane != Lane::Sim || !SILICON_ONLY_SUITES.contains(&b.name.as_str()))
        .collect();
    if let Some(unknown) = o
        .suites
        .iter()
        .find(|s| !binaries.iter().any(|b| &b.name == *s))
    {
        return Err(format!("no test binary named `{unknown}`"));
    }
    Ok(binaries)
}

/// The tests the filters select, and the names of every test of `binaries`, selected or not, to tell an entry whose
/// test is gone from one a filter left out.
fn select(o: &Opts, binaries: &[Built]) -> Result<(Vec<Selected>, BTreeSet<String>), String> {
    let mut selection: Vec<Selected> = Vec::new();
    let mut every: BTreeSet<String> = BTreeSet::new();
    for b in binaries {
        for test in list(&b.exe, false)? {
            let s = Selected::new(b, test);
            every.insert(s.full.clone());
            if o.filters.is_empty() || o.filters.iter().any(|f| s.full.contains(f.as_str())) {
                selection.push(s);
            }
        }
    }
    if selection.is_empty() {
        return Err("no tests selected".into());
    }
    Ok((selection, every))
}

fn silicon_log(root: &Path, stamp: u64) -> PathBuf {
    root.join("target/silicon").join(format!("{stamp}.log"))
}

/// The run's stamp and, on a card, its log. There the stamp is the run ID the docs cite, claimed with the log, and the
/// log is the runner's, fsync'd per line: a line not on disk when the host dies was never written.
fn claim_run(o: &Opts, root: &Path) -> Result<(u64, Option<Mutex<Log>>), String> {
    if o.lane != Lane::Silicon {
        return Ok((unix_secs(), None));
    }
    let dir = root.join("target/silicon");
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stamp = claim_stamp(&dir)?;
    let mut log = Log::open(&silicon_log(root, stamp))?;
    let profile = if o.release { "release" } else { "dev" };
    log.line(&format!(
        "{stamp} boot={} PROFILE {profile} conformance",
        boot_id()
    ))?;
    Ok((stamp, Some(Mutex::new(log))))
}

/// The tests with a limit of their own (`slow`), where it is longer than the run's.
fn limits(groups: &[Group], run: Duration) -> BTreeMap<String, Duration> {
    groups
        .iter()
        .filter_map(|g| g.timeout_secs.map(|s| (g, Duration::from_secs(s))))
        .flat_map(|(g, d)| g.tests.iter().map(move |t| (t.clone(), d.max(run))))
        .collect()
}

/// A burn-flex run, which is compared with no list: its failures.
fn reference_summary(ran: &[Ran]) -> String {
    let failed: Vec<&Ran> = ran.iter().filter(|r| r.verdict != Verdict::Pass).collect();
    let mut summary = format!(
        "burn-flex reference: {} run, {} passed, {} failed\n",
        ran.len(),
        ran.len() - failed.len(),
        failed.len()
    );
    for r in &failed {
        summary += &format!("FAIL {} {}\n", r.verdict, r.full);
    }
    summary
}

#[cfg(test)]
mod tests;
