//! `cargo xtask plan`, `plan-diff` and `plan-fit`: a model's traces built on dummy cards
//! (`tt-dummy`), compared, and their cost estimate fitted to card profiles.
//!
//! A plan runs a test of `crates/tt-tests/tests/plan_models.rs` (named as the silicon benchmark it
//! mirrors) in one process, in release, with `TT_DUMMY=1`: no card is opened, nothing is timed on
//! one. It writes one JSON a trace into `target/plan/<run>/` (`tt_tests::plan::write_plan`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::cli::{Args, Command};
use crate::cmd;
use crate::json::{self, Fields, Json, Reading};
use crate::util::{unix_secs, workspace_root};

mod budget;
mod diff;
mod estimate;
mod fit;
mod nnls;
mod profiled;
mod summary;

pub use budget::{budget, COMMAND as BUDGET_COMMAND};
pub use diff::{diff, COMMAND as DIFF_COMMAND};
pub(crate) use estimate::cost_classes;
pub use estimate::{estimate, COMMAND as ESTIMATE_COMMAND};
pub use fit::{fit, COMMAND as FIT_COMMAND};
pub(crate) use profiled::{align, class_features, op_class, profile_ops, ProfiledOp, FEATURES};
use summary::summary;

pub const COMMAND: Command = Command {
    name: "plan",
    takes: 0..=0,
    valued: &[
        "--filter",
        "--run",
        "--blocks",
        "--card-runs",
        "--fixture",
        "--show",
    ],
    bare: &["--debug"],
    help: Some(USAGE),
};

const USAGE: &str = "\
usage: cargo xtask plan --filter <test> [--run <name>] [--blocks <file>|none]
                        [--card-runs <dir>] [--fixture <file>] [--debug]
       cargo xtask plan --show <dir>

  Builds a model's traces on dummy cards (tt-dummy), which execute nothing, as the
  silicon benchmark <test> builds them on a card, and writes the plan:

    target/plan/<run>/<trace>.json   each op (trace, index, label, what): units,
                                     entries, programs, barrier, GDDR and L1
                                     bytes, FLOPs, est_us; the trace's footprint
                                     per unit, digest, programs_max, refusals
    target/plan/<run>/plan.json      totals per trace, block choices, unanswered
                                     block questions
    target/plan/<run>/<test>.log     the run's output

  <test> is a test of crates/tt-tests/tests/plan_models.rs: qwen4_traced_generation
  (the benchmark's build: TT_QWEN4_LAYERS, TT_GEN_*, TT_TOPOLOGY pass through),
  step305_four_layers_traced, fits_8192_with_chunks_of_1024. <run> defaults to the
  Unix time.

  --blocks <file>  pin the block choices (TT_BLOCK_CHOICES) to a copy of <file>;
                   `none` pins nothing: every product the cache would have measured
                   runs Auto's block and is listed as unanswered. Default: the block
                   file the newest card run of <test> used (its BENCH records'
                   `block_cache`), found in --card-runs (default
                   target/silicon/bench of this workspace, or TT_PLAN_CARD_RUNS) and
                   read from ~/.cache/metalium-rs/blocks (TT_PLAN_CARD_CACHE).
  --fixture <file> the cards' ARC telemetry (TT_DUMMY_FIXTURE); default the
                   development fixture (crates/tt-dummy/fixtures/p150-dev.json).
  --debug          a debug build.
  --show <dir>     only print the summary of a plan made before.

  Profile mode is refused (TT_PROFILE): a dummy's stamps read back as zeros.";

/// The fingerprint of the block file the newest card run of `test` used: the `block_cache` of
/// the newest collection in `dir` with a record of a test whose name ends `test`.
fn last_card_blocks(dir: &Path, test: &str) -> Option<(PathBuf, String)> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .collect();
    files.sort();
    for f in files.iter().rev() {
        let text = std::fs::read_to_string(f).ok()?;
        for line in text.lines().rev() {
            let Ok(line) = Fields::parse(line) else {
                continue;
            };
            if !line.text("test").is_some_and(|t| t.ends_with(test)) {
                continue;
            }
            let record = line.raw("record").and_then(|r| Fields::parse(r).ok());
            if let Some(fp) = record.and_then(|r| r.text("block_cache")) {
                return Some((f.clone(), fp));
            }
        }
    }
    None
}

/// `cargo xtask plan`.
pub fn run(args: &Args) -> Result<(), String> {
    if let Some(dir) = args.get("--show") {
        let dir = Path::new(dir);
        println!("{}", summary(&read_plan(dir)?, &traces(dir)?));
        return Ok(());
    }
    let filter = args.need("--filter")?;
    let test = filter.rsplit("::").next().unwrap_or(filter);
    let blocks = match args.get("--blocks") {
        Some("none") => None,
        Some(file) => Some(PathBuf::from(file)),
        None => Some(last_card_choices(test, args.get("--card-runs"))?),
    };
    make(&Request {
        test,
        run: args
            .get("--run")
            .map_or_else(|| unix_secs().to_string(), str::to_string),
        blocks,
        fixture: args.get("--fixture"),
        debug: args.has("--debug"),
        env: &[],
    })
}

/// The block file the newest card run of `test` used. The runs are in `runs`, else where the environment or the
/// runner puts them.
fn last_card_choices(test: &str, runs: Option<&str>) -> Result<PathBuf, String> {
    let runs = runs
        .map(str::to_string)
        .or_else(|| std::env::var("TT_PLAN_CARD_RUNS").ok())
        .map_or_else(
            || workspace_root().join("target/silicon/bench"),
            PathBuf::from,
        );
    let cache = std::env::var("TT_PLAN_CARD_CACHE").map_or_else(
        |_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".cache/metalium-rs/blocks")
        },
        PathBuf::from,
    );
    let (from, fp) = last_card_blocks(&runs, test).ok_or_else(|| {
        format!(
            "no card run of {test} with a `block_cache` in {}: name a block file with --blocks \
             <file>, or --blocks none",
            runs.display()
        )
    })?;
    println!(
        "plan: block choices {fp}, from the card run {}",
        from.display()
    );
    Ok(cache.join(format!("{fp}.tsv")))
}

/// A plan to make.
struct Request<'a> {
    /// The test of `plan_models` that builds the traces.
    test: &'a str,
    /// The plan's directory under `target/plan`.
    run: String,
    /// The block file its choices are pinned to, if any.
    blocks: Option<PathBuf>,
    fixture: Option<&'a str>,
    debug: bool,
    /// Set for the plan's process on top of this one's environment.
    env: &'a [(String, String)],
}

/// Build the plan `r` asks for and print its summary.
fn make(r: &Request<'_>) -> Result<(), String> {
    if std::env::var_os("TT_PROFILE").is_some() {
        return Err(
            "TT_PROFILE is set: profile mode on a dummy card reads its stamps back as zeros; \
             unset it for a plan"
                .into(),
        );
    }
    let test = r.test;
    let root = workspace_root();
    let dir = root.join("target/plan").join(&r.run);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut cargo = cmd::cargo();
    cargo
        .current_dir(&root)
        .args(["test", "-p", "tt-tests", "--test", "plan_models"]);
    if !r.debug {
        cargo.arg("--release");
    }
    cargo
        .args(["--", "--ignored", "--nocapture", "--exact", test])
        .env("TT_DUMMY", "1")
        .env("TT_PROBE_TRACE_DIGEST", "1")
        .env("TT_PLAN_DIR", &dir)
        .env("TT_PLAN_RUN", &r.run)
        .env("TT_CACHE_DIR", dir.join("cache"));
    // A copy, so nothing this run appends reaches the card's file.
    if let Some(src) = &r.blocks {
        let copy = dir.join("blocks.tsv");
        std::fs::copy(src, &copy).map_err(|e| format!("{}: {e}", src.display()))?;
        cargo.env("TT_BLOCK_CHOICES", &copy);
    } else {
        cargo.env_remove("TT_BLOCK_CHOICES");
    }
    if let Some(f) = r.fixture {
        cargo.env("TT_DUMMY_FIXTURE", f);
    }
    cargo.envs(r.env.iter().map(|(k, v)| (k, v)));
    let log = dir.join(format!("{test}.log"));
    println!(
        "plan: {test} into {} (log {})",
        dir.display(),
        log.display()
    );
    let started = std::time::Instant::now();
    let out = cargo
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .map_err(|e| format!("cargo: {e}"))?;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text += &String::from_utf8_lossy(&out.stderr);
    std::fs::write(&log, &text).map_err(|e| format!("{}: {e}", log.display()))?;
    if !out.status.success() {
        let tail: Vec<&str> = text.lines().rev().take(30).collect();
        return Err(format!(
            "the plan failed ({}); the last lines of {}:\n{}",
            out.status,
            log.display(),
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        ));
    }
    if !text.contains("1 passed") {
        return Err(format!(
            "no test {test} ran in plan_models (see {})",
            log.display()
        ));
    }
    if !dir.join("plan.json").exists() {
        println!(
            "{test} writes no plan; what it printed is in {}",
            log.display()
        );
        return Ok(());
    }
    let plan = read_plan(&dir)?;
    println!(
        "plan: done in {:.0} s\n\n{}",
        started.elapsed().as_secs_f64(),
        summary(&plan, &traces(&dir)?)
    );
    Ok(())
}

/// A plan's `plan.json`.
pub(crate) fn read_plan(dir: &Path) -> Result<Json, String> {
    let p = dir.join("plan.json");
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    json::parse(&text).map_err(|e| format!("{}: {e}", p.display()))
}

/// Every trace file of a plan, by trace name.
pub(crate) fn traces(dir: &Path) -> Result<BTreeMap<String, Json>, String> {
    let mut out = BTreeMap::new();
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for e in rd.filter_map(std::result::Result::ok) {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "json")
            || p.file_name().is_some_and(|n| n == "plan.json")
        {
            continue;
        }
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let v = json::parse(&text).map_err(|e| format!("{}: {e}", p.display()))?;
        out.insert(v["trace"].str().to_string(), v);
    }
    Ok(out)
}
