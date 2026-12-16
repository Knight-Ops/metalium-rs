//! `cargo xtask plan`, `plan-diff` and `plan-fit`: a model's traces built on dummy cards
//! (`tt-dummy`), compared, and their cost estimate fitted to card profiles.
//!
//! A plan runs a test of `crates/tt-tests/tests/plan_models.rs` (named as the silicon benchmark it
//! mirrors) in one process, in release, with `TT_DUMMY=1`: no card is opened, nothing is timed on
//! one. It writes one JSON a trace into `target/plan/<run>/` (`tt_tests::plan::write_plan`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::json::{self, Json};
use crate::util::workspace_root;

pub const USAGE: &str = "\
usage: cargo xtask plan --filter <test> [--run <name>] [--blocks <file>|none]
                        [--card-runs <dir>] [--fixture <file>] [--debug]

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

  Profile mode is refused (TT_PROFILE): a dummy's stamps read back as zeros.";

pub const DIFF_USAGE: &str = "\
usage: cargo xtask plan-diff <before-dir> <after-dir>

  Compares two plans (target/plan/<run>) op by op: each trace's ops joined by
  (index, label, what), the rows whose entries, programs or bytes changed, then
  each trace's totals before and after (ops, entries, programs, bytes, est_us,
  digest). Ops in only one plan are counted after each trace.";

pub const FIT_USAGE: &str = "\
usage: cargo xtask plan-fit --plan <dir> --profile <dir> [--out <file>]

  Fits the plan's cost estimate to a card profile by non-negative least squares:
  each op of the plan (target/plan/<run>/<trace>.json) joined on (trace, index,
  label, what) with the profile's ops.tsv rows (target/silicon/profile/<run>/
  <test>/chip*/ops.tsv), its span_us against its entries on the busiest unit, its
  barrier, its bytes at the prior rates, its FLOPs at the prior peak, and its
  profile stamps (which a plan's entries do not show, fitted and dropped). Writes
  the coefficients as TT_PLAN_COST reads them (default <plan>/cost.txt) and prints
  the fit. The plan must be of the profiled build (commit, knobs, topology).
  Reads the profile only.";

/// The priors (`tt_tests::plan::CostModel::PRIOR`), as the fit scales them.
const PRIOR_ENTRY_US: f64 = 0.33;
const PRIOR_BARRIER_US: f64 = 1.5;
const PRIOR_UNIT_GBPS: f64 = 81.4;
const PRIOR_READ_GBPS: f64 = 487.0;
const PRIOR_WRITE_GBPS: f64 = 389.0;
const PRIOR_PEAK_TFLOPS: f64 = 663.0;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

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
            let Some(t) = crate::silicon::json_field(line, "test") else {
                continue;
            };
            if !t.ends_with(test) {
                continue;
            }
            if let Some(fp) = crate::silicon::json_field(line, "block_cache") {
                return Some((f.clone(), fp));
            }
        }
    }
    None
}

/// `cargo xtask plan`.
pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(USAGE.into());
    }
    let filter = arg(&args, "--filter").ok_or_else(|| USAGE.to_string())?;
    let test = filter.rsplit("::").next().unwrap_or(&filter).to_string();
    if std::env::var_os("TT_PROFILE").is_some() {
        return Err(
            "TT_PROFILE is set: profile mode on a dummy card reads its stamps back as zeros; \
             unset it for a plan"
                .into(),
        );
    }
    let root = workspace_root();
    let run_name = arg(&args, "--run").unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
            .to_string()
    });
    let dir = root.join("target/plan").join(&run_name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // The block choices: a copy, so nothing this run appends reaches the card's file.
    let blocks = match arg(&args, "--blocks").as_deref() {
        Some("none") => None,
        Some(file) => Some(PathBuf::from(file)),
        None => {
            let runs = arg(&args, "--card-runs")
                .or_else(|| std::env::var("TT_PLAN_CARD_RUNS").ok())
                .map_or_else(|| root.join("target/silicon/bench"), PathBuf::from);
            let cache = std::env::var("TT_PLAN_CARD_CACHE").map_or_else(
                |_| {
                    PathBuf::from(std::env::var("HOME").unwrap_or_default())
                        .join(".cache/metalium-rs/blocks")
                },
                PathBuf::from,
            );
            let (from, fp) = last_card_blocks(&runs, &test).ok_or_else(|| {
                format!(
                    "no card run of {test} with a `block_cache` in {}: name a block file with \
                     --blocks <file>, or --blocks none",
                    runs.display()
                )
            })?;
            let file = cache.join(format!("{fp}.tsv"));
            println!(
                "plan: block choices {fp}, from the card run {}",
                from.display()
            );
            Some(file)
        }
    };
    let mut cmd = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    cmd.current_dir(&root)
        .args(["test", "-p", "tt-tests", "--test", "plan_models"]);
    if !args.iter().any(|a| a == "--debug") {
        cmd.arg("--release");
    }
    cmd.args(["--", "--ignored", "--nocapture", "--exact", &test])
        .env("TT_DUMMY", "1")
        .env("TT_PROBE_TRACE_DIGEST", "1")
        .env("TT_PLAN_DIR", &dir)
        .env("TT_PLAN_RUN", &run_name)
        .env("TT_CACHE_DIR", dir.join("cache"));
    if let Some(src) = &blocks {
        let copy = dir.join("blocks.tsv");
        std::fs::copy(src, &copy).map_err(|e| format!("{}: {e}", src.display()))?;
        cmd.env("TT_BLOCK_CHOICES", &copy);
    } else {
        cmd.env_remove("TT_BLOCK_CHOICES");
    }
    if let Some(f) = arg(&args, "--fixture") {
        cmd.env("TT_DUMMY_FIXTURE", f);
    }
    let log = dir.join(format!("{test}.log"));
    println!(
        "plan: {test} into {} (log {})",
        dir.display(),
        log.display()
    );
    let started = std::time::Instant::now();
    let out = cmd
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
    let plan = read_plan(&dir)?;
    println!(
        "plan: done in {:.0} s\n\n{}",
        started.elapsed().as_secs_f64(),
        summary(&plan)
    );
    Ok(())
}

/// A plan's `plan.json`.
fn read_plan(dir: &Path) -> Result<Json, String> {
    let p = dir.join("plan.json");
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    json::parse(&text).map_err(|e| format!("{}: {e}", p.display()))
}

/// Each trace's totals, as a Markdown table.
fn summary(plan: &Json) -> String {
    let mut s = String::from(
        "| trace | digest | ops | entries | max a unit | programs max | GDDR read MB | est us | notes |\n\
         |---|---|--:|--:|--:|--:|--:|--:|---|\n",
    );
    for t in plan.get("traces").arr() {
        let notes: Vec<&str> = t
            .get("notes")
            .arr()
            .iter()
            .map(|n| n.get("kind").str())
            .collect();
        s += &format!(
            "| {} | {} | {} | {} | {} | {} | {:.1} | {:.0} | {} |\n",
            t.get("trace").str(),
            t.get("digest").str(),
            t.get("ops").num(),
            t.get("entries").num(),
            t.get("entries_max").num(),
            t.get("programs_max").num(),
            t.get("gddr_read").num() / 1e6,
            t.get("est_us").num(),
            notes.join(", ")
        );
    }
    let q = plan.get("unanswered_questions").arr().len();
    s += &format!(
        "\nblock choices: {}; unanswered block questions: {q}\n",
        match plan.get("block_cache") {
            Json::Null => "none".to_string(),
            c => format!(
                "{} ({} read{})",
                c.get("path").str(),
                c.get("read").num(),
                if c.get("pinned") == &Json::Bool(true) {
                    ", pinned"
                } else {
                    ""
                }
            ),
        }
    );
    s
}

/// Every trace file of a plan, by trace name.
fn traces(dir: &Path) -> Result<BTreeMap<String, Json>, String> {
    let mut out = BTreeMap::new();
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for e in rd.filter_map(|e| e.ok()) {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "json")
            || p.file_name().is_some_and(|n| n == "plan.json")
        {
            continue;
        }
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let v = json::parse(&text).map_err(|e| format!("{}: {e}", p.display()))?;
        out.insert(v.get("trace").str().to_string(), v);
    }
    Ok(out)
}

type OpKey = (u64, String, String);

fn op_key(op: &Json) -> OpKey {
    (
        op.get("index").num() as u64,
        op.get("label").str().to_string(),
        op.get("what").str().to_string(),
    )
}

/// The fields `plan-diff` compares op by op.
const OP_FIELDS: [&str; 7] = [
    "entries",
    "entries_busiest",
    "programs",
    "program_bytes",
    "gddr_read",
    "gddr_write",
    "l1_bytes",
];

/// The fields `plan-diff` compares trace by trace.
const TRACE_FIELDS: [&str; 10] = [
    "ops",
    "entries",
    "entries_max",
    "top_level",
    "programs_max",
    "cache_held_bytes_max",
    "gddr_read",
    "gddr_write",
    "barriers",
    "est_us",
];

/// `cargo xtask plan-diff`.
pub fn diff(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.len() != 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(DIFF_USAGE.into());
    }
    let (a, b) = (traces(Path::new(&args[0]))?, traces(Path::new(&args[1]))?);
    print!("{}", diff_text(&a, &b));
    Ok(())
}

fn diff_text(a: &BTreeMap<String, Json>, b: &BTreeMap<String, Json>) -> String {
    let mut out = String::new();
    let names: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    for name in &names {
        let (Some(ta), Some(tb)) = (a.get(*name), b.get(*name)) else {
            out += &format!(
                "## {name}\n\nonly in the {} plan\n\n",
                if a.contains_key(*name) {
                    "before"
                } else {
                    "after"
                }
            );
            continue;
        };
        out += &format!("## {name}\n\n");
        let ops_a: BTreeMap<OpKey, &Json> = ta
            .get("op_rows")
            .arr()
            .iter()
            .map(|o| (op_key(o), o))
            .collect();
        let ops_b: BTreeMap<OpKey, &Json> = tb
            .get("op_rows")
            .arr()
            .iter()
            .map(|o| (op_key(o), o))
            .collect();
        let mut rows = String::new();
        for (k, oa) in &ops_a {
            let Some(ob) = ops_b.get(k) else { continue };
            let changed: Vec<String> = OP_FIELDS
                .iter()
                .filter(|f| oa.get(f).num() != ob.get(f).num())
                .map(|f| format!("{f} {} -> {}", oa.get(f).num(), ob.get(f).num()))
                .collect();
            if !changed.is_empty() {
                rows += &format!("| {} | {} | {} | {} |\n", k.0, k.1, k.2, changed.join("; "));
            }
        }
        if rows.is_empty() {
            out += "every op joined is unchanged\n";
        } else {
            out += &format!("| index | label | what | changed |\n|--:|---|---|---|\n{rows}");
        }
        let only_a: Vec<&OpKey> = ops_a.keys().filter(|k| !ops_b.contains_key(*k)).collect();
        let only_b: Vec<&OpKey> = ops_b.keys().filter(|k| !ops_a.contains_key(*k)).collect();
        if !only_a.is_empty() || !only_b.is_empty() {
            out += &format!(
                "\nops only before: {}; only after: {}\n",
                only_a.len(),
                only_b.len()
            );
            for (side, keys) in [("before", &only_a), ("after", &only_b)] {
                for k in keys.iter().take(12) {
                    let o = if side == "before" {
                        ops_a[*k]
                    } else {
                        ops_b[*k]
                    };
                    out += &format!(
                        "- {side}: {} {} `{}`: entries {}, programs {}\n",
                        k.0,
                        k.1,
                        k.2,
                        o.get("entries").num(),
                        o.get("programs").num()
                    );
                }
            }
        }
        out += "\n| total | before | after | change |\n|---|--:|--:|--:|\n";
        for f in TRACE_FIELDS {
            let (x, y) = (ta.get(f).num(), tb.get(f).num());
            let pct = if x != 0.0 {
                format!("{:+.2}%", (y - x) / x * 100.0)
            } else {
                "-".into()
            };
            out += &format!("| {f} | {x} | {y} | {pct} |\n");
        }
        out += &format!(
            "| digest | {} | {} | {} |\n\n",
            ta.get("digest").str(),
            tb.get("digest").str(),
            if ta.get("digest") == tb.get("digest") {
                "same"
            } else {
                "differs"
            }
        );
    }
    out
}

/// Non-negative least squares (Lawson-Hanson's active set, small `n`): `x >= 0` minimising
/// `|A x - b|`, `a` row-major with `n` columns.
pub fn nnls(a: &[Vec<f64>], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    let mut passive = vec![false; n];
    let grad = |x: &[f64]| -> Vec<f64> {
        let mut w = vec![0.0; n];
        for (row, &bi) in a.iter().zip(b) {
            let r = bi - row.iter().zip(x).map(|(p, q)| p * q).sum::<f64>();
            for j in 0..n {
                w[j] += row[j] * r;
            }
        }
        w
    };
    // The unconstrained least squares on the passive columns.
    let solve = |passive: &[bool]| -> Vec<f64> {
        let idx: Vec<usize> = (0..n).filter(|&j| passive[j]).collect();
        let k = idx.len();
        let mut m = vec![vec![0.0; k + 1]; k];
        for (row, &bi) in a.iter().zip(b) {
            for (p, &i) in idx.iter().enumerate() {
                for (q, &j) in idx.iter().enumerate() {
                    m[p][q] += row[i] * row[j];
                }
                m[p][k] += row[i] * bi;
            }
        }
        // Gaussian elimination with partial pivoting.
        for c in 0..k {
            let p = (c..k)
                .max_by(|&u, &v| m[u][c].abs().total_cmp(&m[v][c].abs()))
                .unwrap();
            m.swap(c, p);
            let d = m[c][c];
            if d.abs() < 1e-300 {
                continue;
            }
            for r in 0..k {
                if r != c {
                    let f = m[r][c] / d;
                    for q in c..=k {
                        m[r][q] -= f * m[c][q];
                    }
                }
            }
        }
        let mut z = vec![0.0; n];
        for (p, &i) in idx.iter().enumerate() {
            if m[p][p].abs() > 1e-300 {
                z[i] = m[p][k] / m[p][p];
            }
        }
        z
    };
    for _ in 0..(3 * n + 10) {
        let w = grad(&x);
        let Some(j) = (0..n)
            .filter(|&j| !passive[j] && w[j] > 1e-12)
            .max_by(|&u, &v| w[u].total_cmp(&w[v]))
        else {
            break;
        };
        passive[j] = true;
        loop {
            let z = solve(&passive);
            if (0..n).all(|i| !passive[i] || z[i] > 0.0) {
                x = z;
                break;
            }
            let alpha = (0..n)
                .filter(|&i| passive[i] && z[i] <= 0.0)
                .map(|i| x[i] / (x[i] - z[i]))
                .fold(f64::INFINITY, f64::min);
            for i in 0..n {
                x[i] += alpha * (z[i] - x[i]);
                if passive[i] && x[i] <= 1e-12 {
                    passive[i] = false;
                    x[i] = 0.0;
                }
            }
        }
    }
    x
}

/// A profiled op's key: (trace, index, label, what), as `ops.tsv` and a plan key it.
type ProfileKey = (String, u64, String, String);

/// Every `ops.tsv` under `dir`, its rows by (source, index, label, what) -> span_us.
fn profile_spans(dir: &Path) -> Result<BTreeMap<ProfileKey, Vec<f64>>, String> {
    let mut out: BTreeMap<_, Vec<f64>> = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    let mut found = 0;
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == "ops.tsv") {
                found += 1;
                let text =
                    std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                let mut lines = text.lines();
                let head: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
                let col = |n: &str| head.iter().position(|h| *h == n);
                let (Some(s), Some(i), Some(l), Some(w), Some(sp)) = (
                    col("source"),
                    col("index"),
                    col("label"),
                    col("what"),
                    col("span_us"),
                ) else {
                    return Err(format!("{}: not the profile mode's ops.tsv", p.display()));
                };
                for line in lines {
                    let f: Vec<&str> = line.split('\t').collect();
                    let (Some(idx), Some(span)) = (
                        f.get(i).and_then(|v| v.parse::<u64>().ok()),
                        f.get(sp).and_then(|v| v.parse::<f64>().ok()),
                    ) else {
                        continue;
                    };
                    out.entry((
                        f[s].to_string(),
                        idx,
                        f.get(l).unwrap_or(&"").to_string(),
                        f.get(w).unwrap_or(&"").to_string(),
                    ))
                    .or_default()
                    .push(span);
                }
            }
        }
    }
    if found == 0 {
        return Err(format!("no ops.tsv under {}", dir.display()));
    }
    Ok(out)
}

/// `cargo xtask plan-fit`.
pub fn fit(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(FIT_USAGE.into());
    }
    let plan = PathBuf::from(arg(&args, "--plan").ok_or_else(|| FIT_USAGE.to_string())?);
    let profile = PathBuf::from(arg(&args, "--profile").ok_or_else(|| FIT_USAGE.to_string())?);
    let out = arg(&args, "--out").map_or_else(|| plan.join("cost.txt"), PathBuf::from);
    let spans = profile_spans(&profile)?;
    let plan_traces = traces(&plan)?;
    // Features: entries on the busiest unit, a barrier, bytes in us at the prior rates, FLOPs in
    // us at the prior peak, profile stamps.
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let (mut joined, mut missed) = (0usize, 0usize);
    for (name, t) in &plan_traces {
        for op in t.get("op_rows").arr() {
            let key = (
                name.clone(),
                op.get("index").num() as u64,
                op.get("label").str().to_string(),
                op.get("what").str().to_string(),
            );
            let Some(s) = spans.get(&key) else {
                missed += 1;
                continue;
            };
            let mut s = s.clone();
            s.sort_by(f64::total_cmp);
            let median = s[s.len() / 2];
            let bytes_us = (op.get("unit_bytes_busiest").num() / (PRIOR_UNIT_GBPS * 1e3)).max(
                op.get("gddr_read").num() / (PRIOR_READ_GBPS * 1e3)
                    + op.get("gddr_write").num() / (PRIOR_WRITE_GBPS * 1e3),
            );
            a.push(vec![
                op.get("entries_busiest").num(),
                op.get("barrier").num(),
                bytes_us,
                op.get("flops").num() / (PRIOR_PEAK_TFLOPS * 1e6),
                op.get("stamps").num(),
            ]);
            b.push(median);
            joined += 1;
        }
    }
    if joined < 5 {
        return Err(format!(
            "{joined} ops of the plan joined the profile ({missed} did not): the plan must be of \
             the profiled build (its traces named alike, ops keyed (trace, index, label, what))"
        ));
    }
    let x = nnls(&a, &b, 5);
    let resid: f64 = a
        .iter()
        .zip(&b)
        .map(|(r, &y)| {
            let e = y - r.iter().zip(&x).map(|(p, q)| p * q).sum::<f64>();
            e * e
        })
        .sum::<f64>();
    let total: f64 = b.iter().sum();
    let scale = |c: f64| if c > 0.0 { 1.0 / c } else { f64::INFINITY };
    let text = format!(
        "# cargo xtask plan-fit --plan {} --profile {}\n\
         # {joined} ops joined, {missed} not; rms residual {:.3} us of a mean span {:.3} us\n\
         # stamps_us {:.4} (fitted, not used: the profile's own cost)\n\
         entry_us {:.6}\nbarrier_us {:.6}\nunit_gbps {:.3}\ncard_read_gbps {:.3}\n\
         card_write_gbps {:.3}\npeak_tflops {:.3}\n",
        plan.display(),
        profile.display(),
        (resid / joined as f64).sqrt(),
        total / joined as f64,
        x[4],
        x[0],
        x[1],
        PRIOR_UNIT_GBPS * scale(x[2]),
        PRIOR_READ_GBPS * scale(x[2]),
        PRIOR_WRITE_GBPS * scale(x[2]),
        PRIOR_PEAK_TFLOPS * scale(x[3]),
    );
    std::fs::write(&out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
    print!("{text}");
    println!(
        "\npriors: entry_us {PRIOR_ENTRY_US}, barrier_us {PRIOR_BARRIER_US}; written to {} \
         (TT_PLAN_COST={0})",
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnls_recovers_non_negative_coefficients() {
        // y = 2 a + 0 b + 3 c, with b anti-correlated so plain least squares would go negative.
        let rows: Vec<Vec<f64>> = (0..40)
            .map(|i| {
                let i = i as f64;
                vec![i, 1.0 + (i * 0.7).sin(), (i * 0.3).cos() + 2.0]
            })
            .collect();
        let b: Vec<f64> = rows.iter().map(|r| 2.0 * r[0] + 3.0 * r[2]).collect();
        let x = nnls(&rows, &b, 3);
        assert!(
            (x[0] - 2.0).abs() < 1e-6 && x[1].abs() < 1e-6 && (x[2] - 3.0).abs() < 1e-6,
            "{x:?}"
        );
        // A negative truth is clamped to zero.
        let b: Vec<f64> = rows.iter().map(|r| r[0] - 5.0 * r[1]).collect();
        assert!(nnls(&rows, &b, 3).iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn a_diff_names_the_changed_op_and_the_totals() {
        let t = |entries: u32| {
            json::parse(&format!(
                r#"{{"trace":"Step(64)","digest":"{entries:x}","ops":1,"entries":{entries},
                "op_rows":[{{"index":0,"label":"matmul","what":"gather","entries":{entries}}}]}}"#
            ))
            .unwrap()
        };
        let a = BTreeMap::from([("Step(64)".to_string(), t(10))]);
        let b = BTreeMap::from([("Step(64)".to_string(), t(12))]);
        let d = diff_text(&a, &b);
        assert!(d.contains("entries 10 -> 12"), "{d}");
        assert!(d.contains("| entries | 10 | 12 | +20.00% |"), "{d}");
        assert!(d.contains("differs"), "{d}");
    }
}
