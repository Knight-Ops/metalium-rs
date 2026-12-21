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

pub const DIFF_USAGE: &str = "\
usage: cargo xtask plan-diff <before-dir> <after-dir>

  Compares two plans (target/plan/<run>) op by op: each trace's ops joined by
  (index, label, what), the rows whose entries, programs or bytes changed, then
  each trace's totals before and after (ops, entries, programs, bytes, est_us,
  digest). Ops in only one plan are counted after each trace.";

pub const FIT_USAGE: &str = "\
usage: cargo xtask plan-fit --plan <dir> --profile <dir> [--out <file>]

  Fits the plan's cost estimate to a card profile. Each trace's ops in the plan
  (target/plan/<run>/<trace>.json) are joined with the profile's (target/silicon/
  profile/<run>/<test>/chip*/ops.tsv) by sequence: the longest common subsequence
  of their (label, what), since a profiled build merges barriers a little
  differently and a profile samples windows of a trace. Each op class (its first
  list's name) is fitted by itself, its median span against 1, its entries on the
  busiest unit's stream, its KB through GDDR and L1 to L1 on the busiest unit,
  its MFLOPs, and its mover entries (PAIR reads and writes), entry slots and
  in-L1 copy entries on the busiest unit,
  by non-negative least squares; every op pooled is the fallback (class
  `*`). Writes the classes as TT_PLAN_COST reads them (default <plan>/cost.txt)
  and prints the joins, each trace's sums (card, fit, the plan's estimate) and the
  classes the fit misses most. The plan must be of the profiled build (commit,
  knobs, topology). Reads the profile only.";

pub(crate) fn arg(args: &[String], name: &str) -> Option<String> {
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
    if let Some(dir) = arg(&args, "--show") {
        let dir = Path::new(&dir);
        println!("{}", summary(&read_plan(dir)?, &traces(dir)?));
        return Ok(());
    }
    run_with(args, &[])
}

/// [`run`] with `env` set for the plan's process on top of this one's.
fn run_with(args: Vec<String>, env: &[(String, String)]) -> Result<(), String> {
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
    cmd.envs(env.iter().map(|(k, v)| (k, v)));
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
        summary(&plan, &traces(&dir)?)
    );
    Ok(())
}

pub const BUDGET_USAGE: &str = "\
usage: cargo xtask plan-budget [--config <name>]... [--plan <dir> --config <name>]
                               [--budgets <file>]

  Holds traces' size in check without cards (compute-bound-prefill.md, Q0). For each
  configuration in the budget file (default xtask/trace-budgets.tsv; --config picks
  some), plans it on the dummy device (`cargo xtask plan`, into target/plan/budget-
  <name>), then checks each trace's totals against the file's limits: entries,
  entries_max (the busiest unit's), cache_held_bytes_max (program-cache bytes on the
  fullest unit), gddr_bytes, programs_max, ops, barriers, and refusals (its notes
  that refuse a capture, spread or not). Growth rules compare a metric across two
  configurations (a model at two layer counts): a trace's size must not grow with
  layers. --plan checks an existing plan against one configuration instead of planning.
  Exits non-zero if any limit is exceeded, naming each.

  The file is tab-separated, `#` comments:
    config  <name>  <test>  <blocks file|none>  <env: K=V K=V ...>
    max     <config>  <trace>  <metric>  <limit>
    growth  <config a>  <config b>  <trace>  <metric>  <largest b / a>";

/// One line of the budget file.
#[derive(Debug, Clone, PartialEq)]
enum BudgetLine {
    Config {
        name: String,
        test: String,
        blocks: String,
        env: Vec<(String, String)>,
    },
    Max {
        config: String,
        trace: String,
        metric: String,
        limit: f64,
    },
    Growth {
        a: String,
        b: String,
        trace: String,
        metric: String,
        ratio: f64,
    },
}

fn parse_budgets(text: &str) -> Result<Vec<BudgetLine>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let bad = || format!("line {}: {line:?}", n + 1);
        let num = |s: &str| s.trim().parse::<f64>().map_err(|_| bad());
        out.push(match f.as_slice() {
            ["config", name, test, blocks, env] => BudgetLine::Config {
                name: name.to_string(),
                test: test.to_string(),
                blocks: blocks.to_string(),
                env: env
                    .split_whitespace()
                    .map(|kv| {
                        kv.split_once('=')
                            .map(|(k, v)| (k.to_string(), v.to_string()))
                            .ok_or_else(bad)
                    })
                    .collect::<Result<_, _>>()?,
            },
            ["max", config, trace, metric, limit] => BudgetLine::Max {
                config: config.to_string(),
                trace: trace.to_string(),
                metric: metric.to_string(),
                limit: num(limit)?,
            },
            ["growth", a, b, trace, metric, ratio] => BudgetLine::Growth {
                a: a.to_string(),
                b: b.to_string(),
                trace: trace.to_string(),
                metric: metric.to_string(),
                ratio: num(ratio)?,
            },
            _ => return Err(bad()),
        });
    }
    Ok(out)
}

/// Trace `trace`'s `metric` in `plan`: a field of its totals, or `refusals`, the notes that
/// refuse a capture.
fn trace_metric(plan: &Json, trace: &str, metric: &str) -> Option<f64> {
    let t = plan
        .get("traces")
        .arr()
        .iter()
        .find(|t| t.get("trace").str() == trace)?;
    Some(match metric {
        "refusals" => t
            .get("notes")
            .arr()
            .iter()
            .filter(|n| n.get("kind").str().contains("refused"))
            .count() as f64,
        field => match t.get(field) {
            Json::Null => return None,
            v => v.num(),
        },
    })
}

/// Every limit of `lines` against the plans in `plans` (by configuration): one line each, and
/// whether all hold. A metric a plan doesn't have fails.
fn check_budgets(lines: &[BudgetLine], plans: &BTreeMap<String, Json>) -> (String, bool) {
    let mut out =
        String::from("| config | trace | metric | value | limit | |\n|---|---|---|--:|--:|---|\n");
    let mut ok = true;
    for line in lines {
        match line {
            BudgetLine::Max {
                config,
                trace,
                metric,
                limit,
            } => {
                let Some(plan) = plans.get(config) else {
                    continue;
                };
                let v = trace_metric(plan, trace, metric);
                let pass = v.is_some_and(|v| v <= *limit);
                ok &= pass;
                out += &format!(
                    "| {config} | {trace} | {metric} | {} | {limit} | {} |\n",
                    v.map_or("missing".into(), |v| format!("{v}")),
                    match (pass, v) {
                        (false, _) => "**over**".to_string(),
                        (true, Some(v)) if v < 0.8 * limit => "under by 20%+: tighten".into(),
                        _ => "ok".into(),
                    }
                );
            }
            BudgetLine::Growth {
                a,
                b,
                trace,
                metric,
                ratio,
            } => {
                let (Some(pa), Some(pb)) = (plans.get(a), plans.get(b)) else {
                    continue;
                };
                let r = match (
                    trace_metric(pa, trace, metric),
                    trace_metric(pb, trace, metric),
                ) {
                    (Some(x), Some(y)) if x > 0.0 => Some(y / x),
                    _ => None,
                };
                let pass = r.is_some_and(|r| r <= *ratio);
                ok &= pass;
                out += &format!(
                    "| {b} / {a} | {trace} | {metric} | {} | {ratio} | {} |\n",
                    r.map_or("missing".into(), |r| format!("{r:.3}x")),
                    if pass { "ok" } else { "**grows**" }
                );
            }
            BudgetLine::Config { .. } => {}
        }
    }
    (out, ok)
}

/// `cargo xtask plan-budget`.
pub fn budget(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(BUDGET_USAGE.into());
    }
    let root = workspace_root();
    let file =
        arg(&args, "--budgets").map_or_else(|| root.join("xtask/trace-budgets.tsv"), PathBuf::from);
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let lines = parse_budgets(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let picked: Vec<String> = args
        .windows(2)
        .filter(|w| w[0] == "--config")
        .map(|w| w[1].clone())
        .collect();
    let mut plans = BTreeMap::new();
    if let Some(dir) = arg(&args, "--plan") {
        let [config] = picked.as_slice() else {
            return Err("--plan checks one configuration: name it with --config".into());
        };
        plans.insert(config.clone(), read_plan(Path::new(&dir))?);
    } else {
        for line in &lines {
            let BudgetLine::Config {
                name,
                test,
                blocks,
                env,
            } = line
            else {
                continue;
            };
            if !picked.is_empty() && !picked.contains(name) {
                continue;
            }
            let run = format!("budget-{name}");
            let blocks = match blocks.as_str() {
                "none" => "none".to_string(),
                f => root.join(f).display().to_string(),
            };
            let args = ["--filter", test, "--run", &run, "--blocks", &blocks]
                .map(String::from)
                .to_vec();
            run_with(args, env)?;
            plans.insert(
                name.clone(),
                read_plan(&root.join("target/plan").join(&run))?,
            );
        }
    }
    if plans.is_empty() {
        return Err(format!("no configuration of {} picked", file.display()));
    }
    let (table, ok) = check_budgets(&lines, &plans);
    print!("{table}");
    if ok {
        println!("\nplan-budget: every limit holds");
        Ok(())
    } else {
        Err("plan-budget: a trace is over its budget (above)".into())
    }
}

/// A plan's `plan.json`.
pub(crate) fn read_plan(dir: &Path) -> Result<Json, String> {
    let p = dir.join("plan.json");
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    json::parse(&text).map_err(|e| format!("{}: {e}", p.display()))
}

/// Each trace's totals, as a Markdown table, and what its ops say (`whole`: the trace files, by
/// name, which alone hold the ops).
fn summary(plan: &Json, whole: &BTreeMap<String, Json>) -> String {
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
    for t in plan.get("traces").arr() {
        s += &entry_path(t);
        s += &chunk_room(t);
        s += &traffic(t);
        s += &layers(t);
        let whole = whole.get(t.get("trace").str()).unwrap_or(t);
        s += &pairs(whole);
        s += &copies(whole);
        let mut by = std::collections::BTreeMap::<&str, usize>::new();
        for p in whole
            .get("op_rows")
            .arr()
            .iter()
            .flat_map(|o| o.get("products").arr())
        {
            *by.entry(p.get("by").str()).or_default() += 1;
        }
        if !by.is_empty() {
            let by: Vec<String> = by.iter().map(|(b, n)| format!("{b} {n}")).collect();
            s += &format!(
                "\n{}: who chose each product's block: {}.\n",
                t.get("trace").str(),
                by.join("; ")
            );
        }
        let missed = t.get("in_no_op").num();
        if missed != 0.0 {
            s += &format!(
                "\n{}: {missed:.0} of its {} entries are in no op's count.\n",
                t.get("trace").str(),
                t.get("entries").num()
            );
        }
    }
    s += &crate::plan_score::trust(plan);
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

/// `tt_kernels::profile_mode::CARD_READ_GBPS`.
const CARD_GBPS: f64 = 512.0;

/// A chunk trace's rows, from its name (`Chunk { c: 256, len: 8704 }`, the generation drivers').
fn chunk_rows(name: &str) -> Option<f64> {
    let at = name.find("c: ")? + 3;
    let digits: String = name[at..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok().filter(|&c: &f64| c > 0.0)
}

/// What a chunk's streams are made of, a row at a time and by label, and the largest chunk the
/// GDDR left once it was stored would hold: its streams grow with the rows, all else stays. Scaled
/// to the whole model by its layers where the run marked them (`TT_SECTIONS=1`), as a stream a row
/// and the rows each GB of room holds: the room a whole model leaves is the card's, not this run's.
fn chunk_room(t: &Json) -> String {
    let name = t.get("trace").str();
    let Some(rows) = chunk_rows(name) else {
        return String::new();
    };
    let (entries, stream) = (t.get("entries").num(), t.get("gddr_bytes").num());
    if entries == 0.0 || stream == 0.0 {
        return String::new();
    }
    let labels = t.get("entries_by_label").arr();
    let sum = |k: &str| labels.iter().map(|l| l.get(k).num()).sum::<f64>();
    let (counted, whole, copies) = (sum("entries"), sum("whole_model"), sum("copies"));
    let free = t.get("gddr_free").num();
    let mut s = format!(
        "\n{name}: its streams take {:.1} MB, {:.0} entries and {:.0} KB a row. With {:.2} GB of GDDR \
         left once it was stored, the largest chunk at this context is about **{:.0} rows** with this \
         run's layers (the streams grow with the rows; the weights, caches and programs do not).",
        stream / 1e6,
        entries / rows,
        stream / rows / 1e3,
        free / 1e9,
        rows * (stream + free) / stream,
    );
    if counted > 0.0 && (whole - counted).abs() > 0.5 {
        let a_row = stream / rows * whole / counted;
        s += &format!(
            " Scaled to the whole model's layers, the streams take {:.2} MB a row: each GB of room \
             left after the whole model's weights and caches holds about {:.0} rows.",
            a_row / 1e6,
            1e9 / a_row
        );
    }
    s += "\n\n| label | entries a row | share | of them copies | whole model, a row |\n\
          |---|--:|--:|--:|--:|\n";
    for l in labels.iter().take(15) {
        let e = l.get("entries").num();
        s += &format!(
            "| {} | {:.0} | {:.1}% | {:.0} | {:.0} |\n",
            l.get("label").str(),
            e / rows,
            100.0 * e / entries,
            l.get("copies").num() / rows,
            l.get("whole_model").num() / rows
        );
    }
    s + &format!(
        "| all ({} labels) | {:.0} | | {:.0} | {:.0} |\n",
        labels.len(),
        entries / rows,
        copies / rows,
        whole / rows
    )
}

/// The trace's estimate and traffic scaled from this run's layers to the whole model's.
fn layers(t: &Json) -> String {
    let rows = t.get("layers").arr();
    if rows.is_empty() {
        return String::new();
    }
    let mut s = format!(
        "\n{}: scaled to the whole model (an op inside a layer runs once for each, any other once a \
         replay; all of it one card's time):\n\n| layer | here | whole model | ops | est ms here | est ms, whole model | traffic at \
         full speed, ms here | whole model |\n|---|--:|--:|--:|--:|--:|--:|--:|\n",
        t.get("trace").str()
    );
    let mut all = [0.0; 4];
    for r in rows {
        let (here, of) = (r.get("here").num(), r.get("of").num());
        let est = r.get("est_us").num() / 1e3;
        let moved = r.get("gddr").num() / CARD_GBPS / 1e6;
        let row = [est, est * of / here, moved, moved * of / here];
        for (a, x) in all.iter_mut().zip(row) {
            *a += x;
        }
        s += &format!(
            "| {} | {here} | {of} | {} | {:.1} | {:.1} | {:.1} | {:.1} |\n",
            r.get("kind").str(),
            r.get("ops").num(),
            row[0],
            row[1],
            row[2],
            row[3]
        );
    }
    s + &format!(
        "| all | | | | {:.1} | {:.1} | {:.1} | {:.1} |\n",
        all[0], all[1], all[2], all[3]
    )
}

/// Which op reads back what which other wrote (`tt_kernels::profile_mode::pairs`), the largest
/// over the whole model first.
fn pairs(t: &Json) -> String {
    let ops: BTreeMap<u64, &Json> = t
        .get("op_rows")
        .arr()
        .iter()
        .map(|o| (o.get("index").num() as u64, o))
        .collect();
    // As `tt_kernels::profile_mode::pairs::name`: without the layer, a long joined op cut short.
    let name = |o: &Json| {
        let (section, label) = (o.get("section").str(), o.get("label").str());
        let part = match section.split_once("].") {
            Some((layer, part)) if layer.contains('[') => part,
            _ => section.split('[').next().unwrap_or(section),
        };
        let parts: Vec<&str> = label.split(" + ").collect();
        let label = match parts[..] {
            [first, _, _, .., last] => format!("{first} + ... + {last} ({} parts)", parts.len()),
            _ => label.to_string(),
        };
        match part {
            "" => label,
            part => format!("{part}: {label}"),
        }
    };
    // How many, bytes once, bytes again, bytes over the whole model's layers.
    let mut by: BTreeMap<(String, String), [f64; 4]> = BTreeMap::new();
    for reader in ops.values() {
        let times = t
            .get("layers")
            .arr()
            .iter()
            .find(|l| {
                let layer = format!("{}[", l.get("kind").str());
                reader.get("section").str().starts_with(&layer)
            })
            .map_or(1.0, |l| l.get("of").num() / l.get("here").num());
        for p in reader.get("made_by").arr() {
            let [writer, once, again] = p.arr() else {
                continue;
            };
            let Some(writer) = ops.get(&(writer.num() as u64)) else {
                continue;
            };
            let s = by.entry((name(writer), name(reader))).or_default();
            let bytes = once.num() + again.num();
            // What exceeds all the writer wrote was read before, wherever an index points.
            let most = match writer.get("gddr_write").num() {
                wrote if wrote > 0.0 => once.num().min(wrote),
                _ => once.num(),
            };
            for (s, x) in s.iter_mut().zip([1.0, most, bytes - most, bytes * times]) {
                *s += x;
            }
        }
    }
    if by.is_empty() {
        return String::new();
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by(|a, b| b.1[3].total_cmp(&a.1[3]));
    let mut s = format!(
        "\n{}: who reads back what who wrote, the largest first. A value with several readers is in several \
         rows. What an index on the card may skip is counted as read, so such a row is the most it can be.\n\n| written by | read by | pairs | MB read | of it again | whole model, MB |\n\
         |---|---|--:|--:|--:|--:|\n",
        t.get("trace").str()
    );
    for ((writer, reader), [n, once, again, model]) in rows.iter().take(20) {
        s += &format!(
            "| {writer} | {reader} | {n} | {:.1} | {:.1} | {:.1} |\n",
            (once + again) / 1e6,
            again / 1e6,
            model / 1e6
        );
    }
    s
}

/// The ops that only move data and read it more than four times over
/// (`tt_kernels::profile_mode::copies`), and how many moves cannot be judged.
fn copies(t: &Json) -> String {
    let ops = t.get("op_rows").arr();
    // `launches`: on every unit, and on the busiest.
    let launches = |o: &Json| o.get("launches").arr().first().map_or(0.0, Json::num);
    let moves = || ops.iter().filter(|o| launches(o) == 0.0);
    let hidden = |o: &Json| o.get("addresses_not_known").get("read").num();
    let placed =
        |o: &Json| o.get("gddr_read").num() - o.get("program_read_bytes").num() - hidden(o);
    let distinct = |o: &Json| o.get("gddr_read_distinct").num();
    let mut rows: Vec<&Json> = moves()
        .filter(|o| distinct(o) > 0.0 && placed(o) > 4.0 * distinct(o))
        .collect();
    let mut s = String::new();
    if !rows.is_empty() {
        rows.sort_by(|a, b| (placed(b) - distinct(b)).total_cmp(&(placed(a) - distinct(a))));
        s += &format!(
            "\n**Warning: {}: {} ops only move data and read it more than 4 times over, {:.1} MB more than \
             they need.**\n\n| op | label | what | section | read MB | distinct MB | times over |\n\
             |--:|---|---|---|--:|--:|--:|\n",
            t.get("trace").str(),
            rows.len(),
            rows.iter().map(|o| placed(o) - distinct(o)).sum::<f64>() / 1e6
        );
        for o in rows.iter().take(20) {
            s += &format!(
                "| {} | {} | {} | {} | {:.2} | {:.2} | {:.1} |\n",
                o.get("index").num(),
                o.get("label").str(),
                o.get("what").str(),
                o.get("section").str(),
                placed(o) / 1e6,
                distinct(o) / 1e6,
                placed(o) / distinct(o)
            );
        }
    }
    let unknown = moves().filter(|o| hidden(o) > 0.0).count();
    if unknown > 0 {
        s += &format!(
            "\n{}: {unknown} more ops only move data and read rows that an index on the card chooses: how \
             often they read the same row is not known.\n",
            t.get("trace").str()
        );
    }
    s
}

/// The trace's GDDR traffic at the card's full rate, and where its bytes come from.
fn traffic(t: &Json) -> String {
    let bytes = t.get("gddr_read").num() + t.get("gddr_write").num();
    if bytes == 0.0 || t.get("traffic").get("read").arr().is_empty() {
        return String::new();
    }
    let ms = |b: f64| b / CARD_GBPS / 1e6;
    let w = t.get("traffic");
    let parts: Vec<String> = w
        .get("summary")
        .arr()
        .iter()
        .map(|p| (p.get("what").str(), p.get("bytes").num()))
        .filter(|p| p.1 > 0.0)
        .map(|(what, b)| format!("{what} {:.2} GB ({:.0}%)", b / 1e9, 100.0 * b / bytes))
        .collect();
    let mut s = format!(
        "\n{}: traffic at full speed {:.1} ms ({:.1} MB read, {:.1} MB written, at {CARD_GBPS} GB/s, counted \
         and not measured): {}.\n\n| bytes | MB | read again, MB | ms at full speed |\n\
         |---|--:|--:|--:|\n",
        t.get("trace").str(),
        ms(bytes),
        t.get("gddr_read").num() / 1e6,
        t.get("gddr_write").num() / 1e6,
        parts.join(", "),
    );
    for r in w.get("read").arr() {
        let b: Vec<f64> = r.get("bytes").arr().iter().map(|b| b.num()).collect();
        let (first, again) = (b.first().unwrap_or(&0.0), b.get(1).unwrap_or(&0.0));
        if first + again > 0.0 {
            s += &format!(
                "| read: {} | {:.1} | {:.1} | {:.1} |\n",
                r.get("from").str(),
                (first + again) / 1e6,
                again / 1e6,
                ms(first + again)
            );
        }
    }
    for (what, key) in [
        ("of values the trace made", "picked_made"),
        ("of weights and inputs", "picked_constant"),
    ] {
        let b = w.get(key).num();
        if b > 0.0 {
            s += &format!(
                "| address not known: rows {what} | {:.1} | | {:.1} |\n",
                b / 1e6,
                ms(b)
            );
        }
    }
    for (how, key) in [("read again", "again"), ("written", "written")] {
        for p in w.get(key).arr() {
            let b = p.get("bytes").num();
            if b > 0.0 {
                s += &format!(
                    "| {how}: {} | {:.1} | | {:.1} |\n",
                    p.get("what").str(),
                    b / 1e6,
                    ms(b)
                );
            }
        }
    }
    s
}

/// A trace's path through its movers' entries, as Markdown; empty for a plan without it.
fn entry_path(t: &Json) -> String {
    let path = t.get("entry_path");
    let of = |k: &str| {
        let v = path.get(k).arr();
        (
            v.first().map_or(0.0, Json::num),
            v.get(1).map_or(0.0, Json::num),
        )
    };
    let (busiest, mean) = of("all");
    if busiest == 0.0 {
        return String::new();
    }
    let mut s = format!(
        "\n{}: every op waits for its slowest unit, so its entries' path is each op's busiest unit \
         summed, {busiest:.0}; dealt evenly it would be {mean:.0}, so {:.1}% of it is uneven work.\n\n\
         | entries | path | even | uneven |\n|---|--:|--:|--:|\n",
        t.get("trace").str(),
        100.0 * (busiest - mean) / busiest,
    );
    for (k, name) in [
        ("b", "core B holds"),
        ("nc", "core NC holds"),
        ("b_run", "core B runs, records expanded"),
        ("nc_run", "core NC runs, records expanded"),
    ] {
        let (b, m) = of(k);
        s += &format!("| {name} | {b:.0} | {m:.0} | {:.0} |\n", b - m);
    }
    s += "\n| most uneven ops | kernels | ops | busiest, summed | mean, summed | uneven |\n\
          |---|---|--:|--:|--:|--:|\n";
    for o in path.get("uneven").arr().iter().take(10) {
        let (b, m) = (o.get("busiest").num(), o.get("mean").num());
        s += &format!(
            "| {} | {} | {} | {b:.0} | {m:.0} | {:.0} |\n",
            o.get("label").str(),
            o.get("what").str(),
            o.get("ops").num(),
            b - m
        );
    }
    s
}

/// Every trace file of a plan, by trace name.
pub(crate) fn traces(dir: &Path) -> Result<BTreeMap<String, Json>, String> {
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

/// Non-negative least squares, exactly, for small `n`: `x >= 0` minimising `|A x - b|`, `a`
/// row-major with `n` columns. Every subset of the columns is solved unconstrained and the best
/// solution with no negative coefficient kept (2^n solves of at most n unknowns): the optimum's
/// nonzero coefficients are some subset's unconstrained solution. An active-set method looped
/// forever here on collinear features (a class whose entries and mover entries rise together);
/// enumeration cannot, and a singular subset is skipped.
pub fn nnls(a: &[Vec<f64>], b: &[f64], n: usize) -> Vec<f64> {
    nnls_at_most(a, b, n, n)
}

/// [`nnls`] with at most `terms` nonzero coefficients: the best subset of that size or less.
pub fn nnls_at_most(a: &[Vec<f64>], b: &[f64], n: usize, terms: usize) -> Vec<f64> {
    assert!(n <= 12, "nnls enumerates 2^n subsets: n = {n}");
    // The normal equations once: `A^T A` and `A^T b`.
    let mut ata = vec![vec![0.0; n]; n];
    let mut atb = vec![0.0; n];
    for (row, &bi) in a.iter().zip(b) {
        for i in 0..n {
            atb[i] += row[i] * bi;
            for j in 0..n {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    // Each column scaled to unit norm, so features of any units (an intercept, mover entries in
    // the tens of thousands) meet one singularity test; the solution is scaled back.
    let norm: Vec<f64> = (0..n)
        .map(|j| {
            if ata[j][j] > 0.0 {
                ata[j][j].sqrt()
            } else {
                1.0
            }
        })
        .collect();
    for i in 0..n {
        atb[i] /= norm[i];
        for j in 0..n {
            ata[i][j] /= norm[i] * norm[j];
        }
    }
    let btb: f64 = b.iter().map(|v| v * v).sum();
    let mut best = (vec![0.0; n], btb);
    for mask in 1u32..(1 << n) {
        if mask.count_ones() as usize > terms {
            continue;
        }
        let idx: Vec<usize> = (0..n).filter(|&j| mask >> j & 1 == 1).collect();
        let k = idx.len();
        let mut m: Vec<Vec<f64>> = idx
            .iter()
            .map(|&i| {
                let mut r: Vec<f64> = idx.iter().map(|&j| ata[i][j]).collect();
                r.push(atb[i]);
                r
            })
            .collect();
        // Gaussian elimination with partial pivoting; a (near) singular subset is skipped.
        let mut singular = false;
        for c in 0..k {
            let p = (c..k)
                .max_by(|&u, &v| m[u][c].abs().total_cmp(&m[v][c].abs()))
                .unwrap();
            m.swap(c, p);
            let d = m[c][c];
            if d.abs() <= 1e-10 {
                singular = true;
                break;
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
        if singular {
            continue;
        }
        let z: Vec<f64> = (0..k).map(|p| m[p][k] / m[p][p]).collect();
        if z.iter().any(|&v| v < 0.0 || !v.is_finite()) {
            continue;
        }
        // |A x - b|^2 = x^T A^T A x - 2 x^T A^T b + b^T b.
        let mut rss = btb;
        for (p, &i) in idx.iter().enumerate() {
            rss -= 2.0 * z[p] * atb[i];
            for (q, &j) in idx.iter().enumerate() {
                rss += z[p] * z[q] * ata[i][j];
            }
        }
        if rss < best.1 {
            let mut x = vec![0.0; n];
            for (p, &i) in idx.iter().enumerate() {
                x[i] = z[p] / norm[i];
            }
            best = (x, rss);
        }
    }
    best.0
}

pub const ESTIMATE_USAGE: &str = "\
usage: cargo xtask plan-estimate --cost <file> <plan dir>...

  Each plan's traces estimated with a plan-fit file's classes (each op its class's
  cost, the pooled `*` where the fit saw no op of its class), side by side: what
  the plans would cost on the profiled card, without building them again. The
  ops of classes the fit did not see are counted per plan.";

/// A `plan-fit` file's classes (`tt_tests::plan::CostModel::parse`'s `class` lines).
pub(crate) fn cost_classes(text: &str) -> Result<BTreeMap<String, [f64; FEATURES]>, String> {
    let mut out = BTreeMap::new();
    for line in text.lines().map(str::trim) {
        let Some(rest) = line.strip_prefix("class ") else {
            continue;
        };
        let mut f = rest.splitn(FEATURES + 1, ' ');
        let mut c = [0.0; FEATURES];
        for v in &mut c {
            *v = f
                .next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("`{line}`: {FEATURES} coefficients first"))?;
        }
        let name = f.next().filter(|n| !n.is_empty());
        out.insert(
            name.ok_or_else(|| format!("`{line}` names no class"))?
                .to_string(),
            c,
        );
    }
    if !out.contains_key("*") {
        return Err("no pooled class `*`: not a plan-fit file".into());
    }
    Ok(out)
}

/// `cargo xtask plan-estimate`.
pub fn estimate(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(ESTIMATE_USAGE.into());
    }
    let cost = arg(&args, "--cost").ok_or_else(|| ESTIMATE_USAGE.to_string())?;
    let classes =
        cost_classes(&std::fs::read_to_string(&cost).map_err(|e| format!("{cost}: {e}"))?)
            .map_err(|e| format!("{cost}: {e}"))?;
    let dirs: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| *a != "--cost" && (*i == 0 || args[i - 1] != "--cost"))
        .map(|(_, a)| a)
        .collect();
    if dirs.is_empty() {
        return Err(ESTIMATE_USAGE.into());
    }
    // Each trace's cell a plan: (us, ops, ops of classes the fit did not see).
    type Cell = Option<(f64, usize, usize)>;
    let mut table: BTreeMap<String, Vec<Cell>> = BTreeMap::new();
    for (k, d) in dirs.iter().enumerate() {
        for (name, t) in traces(Path::new(d))? {
            let (mut us, mut unseen) = (0.0, 0);
            let ops = t.get("op_rows").arr();
            for op in ops {
                let c = match classes.get(op_class(op.get("what").str())) {
                    Some(c) => c,
                    None => {
                        unseen += 1;
                        &classes["*"]
                    }
                };
                us += class_features(op)
                    .iter()
                    .zip(c)
                    .map(|(f, c)| f * c)
                    .sum::<f64>();
            }
            table.entry(name).or_insert_with(|| vec![None; dirs.len()])[k] =
                Some((us, ops.len(), unseen));
        }
    }
    let mut out = format!("cost: {cost}\n\n| trace |");
    for d in &dirs {
        out += &format!(" {d} |");
    }
    out += "\n|---|";
    out += &"--:|".repeat(dirs.len());
    out += "\n";
    for (name, cells) in &table {
        out += &format!("| {name} |");
        for (k, c) in cells.iter().enumerate() {
            out += &match (c, cells[0]) {
                (Some((us, n, unseen)), Some((base, ..))) if k > 0 => format!(
                    " {:.3} ms ({:+.1}%), {n} ops, {unseen} unseen |",
                    us / 1e3,
                    (us - base) / base * 100.0
                ),
                (Some((us, n, unseen)), _) => {
                    format!(" {:.3} ms, {n} ops, {unseen} unseen |", us / 1e3)
                }
                (None, _) => " - |".into(),
            };
        }
        out += "\n";
    }
    print!("{out}");
    Ok(())
}

/// A profiled op: its index in its trace, label, first list's name and median span.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ProfiledOp {
    pub index: u64,
    pub label: String,
    pub what: String,
    pub span_us: f64,
}

/// Every `ops.tsv` under `dir`: each trace's (`source`) ops, by index, with the median of their
/// spans over the replays that sampled them. Eager ops are not a trace's.
pub(crate) fn profile_ops(dir: &Path) -> Result<BTreeMap<String, Vec<ProfiledOp>>, String> {
    type Key = (u64, String, String);
    let mut spans: BTreeMap<String, BTreeMap<Key, Vec<f64>>> = BTreeMap::new();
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
                    if f[s] == "eager" {
                        continue;
                    }
                    spans
                        .entry(f[s].to_string())
                        .or_default()
                        .entry((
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
    Ok(spans
        .into_iter()
        .map(|(trace, ops)| {
            let ops = ops
                .into_iter()
                .map(|((index, label, what), mut s)| {
                    s.sort_by(f64::total_cmp);
                    ProfiledOp {
                        index,
                        label,
                        what,
                        span_us: s[s.len() / 2],
                    }
                })
                .collect();
            (trace, ops)
        })
        .collect())
}

/// Every `replays.tsv` under `dir`: each trace's median replay wall time, us, over the replays
/// that recorded one.
fn profile_walls(dir: &Path) -> Result<BTreeMap<String, f64>, String> {
    let mut walls: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == "replays.tsv") {
                let text =
                    std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                let mut lines = text.lines();
                let head: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
                let col = |n: &str| head.iter().position(|h| *h == n);
                let (Some(s), Some(w)) = (col("source"), col("wall_us")) else {
                    return Err(format!(
                        "{}: not the profile mode's replays.tsv",
                        p.display()
                    ));
                };
                for line in lines {
                    let f: Vec<&str> = line.split('\t').collect();
                    if let (Some(src), Some(wall)) =
                        (f.get(s), f.get(w).and_then(|v| v.parse::<f64>().ok()))
                    {
                        walls.entry(src.to_string()).or_default().push(wall);
                    }
                }
            }
        }
    }
    Ok(walls
        .into_iter()
        .map(|(t, mut w)| {
            w.sort_by(f64::total_cmp);
            (t, w[w.len() / 2])
        })
        .collect())
}

/// The longest common subsequence of `a` and `b` (pairs of indices, in order): how a plan's ops
/// and a profile's are joined. A profiled build is not the plan's op for op (its stamps change
/// how barriers merge, so a merge one op earlier moves every later index), and a profile samples
/// windows of a trace's ops; the ops still run in the same order.
pub(crate) fn align<T: PartialEq>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    let (n, m) = (a.len(), b.len());
    let w = m + 1;
    let mut len = vec![0u32; (n + 1) * w];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            len[i * w + j] = if a[i] == b[j] {
                len[(i + 1) * w + j + 1] + 1
            } else {
                len[(i + 1) * w + j].max(len[i * w + j + 1])
            };
        }
    }
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < n && j < m {
        if a[i] == b[j] {
            out.push((i, j));
            i += 1;
            j += 1;
        } else if len[(i + 1) * w + j] >= len[i * w + j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// An op's class (`tt_tests::plan::op_class`): its first list's name.
pub(crate) fn op_class(what: &str) -> &str {
    what.split(" + ").next().unwrap_or(what)
}

/// How many features a class is fitted on.
pub(crate) const FEATURES: usize = 8;

/// The features a class is fitted on (`tt_tests::plan::ClassCost::features`): 1, entries on the
/// busiest unit's stream, KB through GDDR on it, KB L1 to L1 on it, MFLOPs, and on it mover
/// entries, entry slots of every kind and in-L1 copy entries.
pub(crate) fn class_features(op: &Json) -> [f64; FEATURES] {
    [
        1.0,
        op.get("entries_busiest").num(),
        op.get("unit_bytes_busiest").num() / 1e3,
        op.get("l1_bytes_busiest").num() / 1e3,
        op.get("flops").num() / 1e6,
        op.get("moves_busiest").num(),
        op.get("listed_busiest").num(),
        op.get("copies_busiest").num(),
    ]
}

/// One plan op joined with its profiled span.
struct Joined<'a> {
    trace: &'a str,
    class: &'a str,
    op: &'a Json,
    span_us: f64,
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
    let terms: usize = match arg(&args, "--terms") {
        Some(t) => t.parse().map_err(|_| format!("--terms {t}: a count"))?,
        None => FEATURES,
    };
    let profiled = profile_ops(&profile)?;
    let plan_traces = traces(&plan)?;
    let walls = profile_walls(&profile)?;
    let mut joined: Vec<Joined> = Vec::new();
    // Each trace's ops no replay measured (an op of more stamps than a window holds overflows
    // every window it is in: a QSA top-k's sort).
    let mut unmeasured: BTreeMap<&str, Vec<&Json>> = BTreeMap::new();
    let mut report =
        String::from("| trace | plan ops | profiled ops | joined |\n|---|--:|--:|--:|\n");
    for (name, t) in &plan_traces {
        let mut ops: Vec<&Json> = t.get("op_rows").arr().iter().collect();
        ops.sort_by_key(|o| o.get("index").num() as u64);
        let prof = profiled.get(name).map_or(&[][..], Vec::as_slice);
        let a: Vec<(&str, &str)> = ops
            .iter()
            .map(|o| (o.get("label").str(), o.get("what").str()))
            .collect();
        let b: Vec<(&str, &str)> = prof
            .iter()
            .map(|p| (p.label.as_str(), p.what.as_str()))
            .collect();
        let pairs = align(&a, &b);
        report += &format!(
            "| {name} | {} | {} | {} |\n",
            ops.len(),
            prof.len(),
            pairs.len()
        );
        let mut hit = vec![false; ops.len()];
        for &(i, _) in &pairs {
            hit[i] = true;
        }
        unmeasured.insert(
            name,
            ops.iter()
                .zip(&hit)
                .filter(|(_, h)| !**h)
                .map(|(o, _)| *o)
                .collect(),
        );
        for (i, j) in pairs {
            joined.push(Joined {
                trace: name,
                class: op_class(ops[i].get("what").str()),
                op: ops[i],
                span_us: prof[j].span_us,
            });
        }
    }
    if joined.len() < 5 {
        return Err(format!(
            "{} ops of the plan joined the profile: the plan must be of the profiled build \
             (its traces named alike, its ops in the same order)\n{report}",
            joined.len()
        ));
    }
    // Each class by itself, and every op pooled (`*`, for the classes the profile did not see).
    let mut classes: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, j) in joined.iter().enumerate() {
        classes.entry(j.class).or_default().push(i);
    }
    let fit_of = |ix: &[usize]| -> Vec<f64> {
        let a: Vec<Vec<f64>> = ix
            .iter()
            .map(|&i| class_features(joined[i].op).to_vec())
            .collect();
        let b: Vec<f64> = ix.iter().map(|&i| joined[i].span_us).collect();
        nnls_at_most(&a, &b, FEATURES, terms)
    };
    let predict = |x: &[f64], op: &Json| {
        class_features(op)
            .iter()
            .zip(x)
            .map(|(f, c)| f * c)
            .sum::<f64>()
    };
    let pooled = fit_of(&(0..joined.len()).collect::<Vec<_>>());
    let mut pred = vec![0.0; joined.len()];
    let mut lines = Vec::new();
    for (c, ix) in &classes {
        let x = fit_of(ix);
        for &i in ix {
            pred[i] = predict(&x, joined[i].op);
        }
        lines.push((*c, x, ix.len()));
    }
    let y: Vec<f64> = joined.iter().map(|j| j.span_us).collect();
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let rss: f64 = y.iter().zip(&pred).map(|(a, b)| (a - b) * (a - b)).sum();
    let tss: f64 = y.iter().map(|a| (a - mean) * (a - mean)).sum();
    let pooled_rss: f64 = joined
        .iter()
        .map(|j| (j.span_us - predict(&pooled, j.op)).powi(2))
        .sum();
    let mut text = format!(
        "# cargo xtask plan-fit --plan {} --profile {}\n\
         # {} ops joined by sequence; {} classes: rms {:.2} us of a mean span {mean:.2} us, \
         R^2 {:.3} (pooled alone: R^2 {:.3})\n\
         # class <intercept_us> <entry_us> <unit_kb_us> <l1_kb_us> <mflop_us> <move_us> <slot_us> <copy_us> <name>\n",
        plan.display(),
        profile.display(),
        joined.len(),
        classes.len(),
        (rss / y.len() as f64).sqrt(),
        1.0 - rss / tss,
        1.0 - pooled_rss / tss,
    );
    let class_line = |name: &str, x: &[f64]| {
        format!(
            "class {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {name}\n",
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
        )
    };
    text += &class_line("*", &pooled);
    for (c, x, n) in &lines {
        text += &format!("# {n} ops\n");
        text += &class_line(c, x);
    }
    // The classes no replay measured an op of: each a cost an op, from what each trace's median
    // replay took beyond its measured ops' spans and the fit's estimate of its other unmeasured
    // ops (non-negative least squares over the traces).
    let fitted: BTreeMap<&str, &Vec<f64>> = lines.iter().map(|(c, x, _)| (*c, x)).collect();
    let mut unseen: Vec<&str> = unmeasured
        .values()
        .flatten()
        .map(|o| op_class(o.get("what").str()))
        .filter(|c| !fitted.contains_key(c))
        .collect();
    unseen.sort_unstable();
    unseen.dedup();
    let mut beyond = String::new();
    if !unseen.is_empty() {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (t, ops) in &unmeasured {
            let Some(&wall) = walls.get(*t) else {
                continue;
            };
            let spans: f64 = joined
                .iter()
                .filter(|j| j.trace == *t)
                .map(|j| j.span_us)
                .sum();
            let mut rest = wall - spans;
            let mut row = vec![0.0; unseen.len()];
            for o in ops {
                let c = op_class(o.get("what").str());
                match fitted.get(c) {
                    Some(x) => rest -= predict(x, o),
                    None => row[unseen.binary_search(&c).unwrap()] += 1.0,
                }
            }
            beyond += &format!(
                "| {t} | {wall:.0} | {spans:.0} | {} | {rest:.0} |\n",
                ops.len()
            );
            a.push(row);
            b.push(rest);
        }
        let x = nnls(&a, &b, unseen.len());
        text += "# classes no replay measured: a cost an op from the replays' walls\n";
        for (c, us) in unseen.iter().zip(&x) {
            text += &class_line(c, &[*us, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
    }
    std::fs::write(&out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
    // Each trace's joined ops: the card's sum, the fit's and the plan's own estimate.
    let mut by_trace: BTreeMap<&str, [f64; 3]> = BTreeMap::new();
    for (j, p) in joined.iter().zip(&pred) {
        let t = by_trace.entry(j.trace).or_default();
        t[0] += j.span_us;
        t[1] += p;
        t[2] += j.op.get("est_us").num();
    }
    report += "\n| trace (joined ops) | card us | fit us | plan est_us |\n|---|--:|--:|--:|\n";
    for (t, [c, f, e]) in &by_trace {
        report += &format!(
            "| {t} | {c:.0} | {f:.0} ({:+.1}%) | {e:.0} |\n",
            (f - c) / c * 100.0
        );
    }
    // The classes whose sums the fit misses most, trace by trace.
    let mut cells: BTreeMap<(&str, &str), [f64; 3]> = BTreeMap::new();
    for (j, p) in joined.iter().zip(&pred) {
        let c = cells.entry((j.trace, j.class)).or_default();
        c[0] += j.span_us;
        c[1] += p;
        c[2] += 1.0;
    }
    let mut worst: Vec<_> = cells.into_iter().collect();
    worst.sort_by(|a, b| (b.1[1] - b.1[0]).abs().total_cmp(&(a.1[1] - a.1[0]).abs()));
    report += "\n| trace | class | ops | card us | fit us |\n|---|---|--:|--:|--:|\n";
    for ((t, c), [card, f, n]) in worst.iter().take(12) {
        report += &format!("| {t} | {c} | {n} | {card:.0} | {f:.0} |\n");
    }
    if !beyond.is_empty() {
        report += "\n| trace | median replay us | measured spans us | unmeasured ops | left for unmeasured classes us |\n|---|--:|--:|--:|--:|\n";
        report += &beyond;
    }
    print!("{text}\n{report}");
    println!("\nwritten to {} (TT_PLAN_COST={0})", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chunk trace says how many rows its streams cost and where they come from; the largest
    /// chunk is the rows the free GDDR and its own streams would hold. A trace that is not a
    /// chunk, or has no streams, says nothing.
    #[test]
    fn a_chunk_trace_names_its_entries_a_row_and_the_largest_chunk() {
        assert_eq!(chunk_rows("Chunk { c: 256, len: 8704 }"), Some(256.0));
        assert_eq!(chunk_rows("Step(8704)"), None);
        let t = crate::json::parse(
            r#"{"trace": "Chunk { c: 256, len: 8704 }", "entries": 2560, "gddr_bytes": 1000000,
                "gddr_free": 3000000, "entries_by_label": [
                  {"label": "float_reshape", "entries": 1536, "whole_model": 15360, "copies": 1280},
                  {"label": "matmul", "entries": 1024, "whole_model": 1024, "copies": 0}]}"#,
        )
        .unwrap();
        let s = chunk_room(&t);
        assert!(s.contains("10 entries and 4 KB a row"), "{s}");
        assert!(s.contains("about **1024 rows**"), "{s}");
        assert!(s.contains("| float_reshape | 6 | 60.0% | 5 | 60 |"), "{s}");
        assert!(s.contains("| all (2 labels) | 10 | | 5 | 64 |"), "{s}");
        // 16,384 counted whole-model entries of 2,560: 6.4 times 3,906 B a row, 25 KB; 40,000 rows a GB.
        assert!(s.contains("the streams take 0.03 MB a row"), "{s}");
        assert!(s.contains("holds about 40000 rows"), "{s}");
        let step = crate::json::parse(r#"{"trace": "Step(8704)", "entries": 10}"#).unwrap();
        assert_eq!(chunk_room(&step), "");
    }

    /// What the summary says of a trace's ops comes from the trace's own file: `plan.json` has
    /// none. An op with kernels is not warned about, nor rows an index on the card picks.
    #[test]
    fn the_summary_reads_the_ops_from_the_trace_files() {
        let op = |index: u32, launches: u32, read: u32, hidden: u32| {
            format!(
                r#"{{"index": {index}, "label": "float_reshape", "what": "native repack",
                    "launches": [{launches}, {launches}], "gddr_read": {read},
                    "program_read_bytes": 0, "gddr_read_distinct": 1000000,
                    "addresses_not_known": {{"read": {hidden}}},
                    "products": [{{"by": "planner"}}]}}"#
            )
        };
        let ops = [
            op(1, 0, 9_000_000, 0),
            op(2, 5, 9_000_000, 0),
            op(3, 0, 9_000_000, 8_500_000),
            op(4, 0, 4_000_000, 0),
        ];
        let plan = json::parse(r#"{"traces": [{"trace": "Chunk"}]}"#).unwrap();
        let file = format!(r#"{{"trace": "Chunk", "op_rows": [{}]}}"#, ops.join(","));
        let whole = [("Chunk".to_string(), json::parse(&file).unwrap())].into();
        let out = summary(&plan, &whole);
        assert!(
            out.contains("Chunk: 1 ops only move data and read it more than 4 times over, 8.0 MB"),
            "{out}"
        );
        assert!(
            out.contains("| 1 | float_reshape |") && !out.contains("| 2 | float"),
            "{out}"
        );
        assert!(out.contains("Chunk: 1 more ops only move data"), "{out}");
        assert!(
            out.contains("who chose each product's block: planner 4"),
            "{out}"
        );
        // The negative control: without the files there is nothing to say of the ops.
        assert!(!summary(&plan, &BTreeMap::new()).contains("only move data"));
    }

    /// The budget file parses; a limit holds or names what is over; a missing metric fails; the
    /// notes that refuse a capture are counted; a growth rule compares two configurations.
    /// A pair is named by its part of the layer, whatever the kind of layer, and scaled by the
    /// reader's. **Control:** ops that read nobody's values give no table.
    #[test]
    fn pairs_are_summed_over_the_kinds_of_layer() {
        let op = |index: u32, label: &str, section: &str, made_by: &str| {
            format!(
                r#"{{"index": {index}, "label": "{label}", "section": "{section}", "gddr_write": 800000,
                    "made_by": [{made_by}]}}"#
            )
        };
        let table = |first: &str, second: &str| {
            let ops = [
                op(0, "w + x + y + z", "a[1/10].in", ""),
                op(1, "r", "a[1/10].in", first),
                op(2, "w + x + y + z", "b[3/6].in", ""),
                op(3, "r", "b[3/6].in", second),
            ];
            let t = format!(
                r#"{{"trace": "T", "layers": [{{"kind": "a", "here": 1, "of": 10}},
                    {{"kind": "b", "here": 3, "of": 6}}], "op_rows": [{}]}}"#,
                ops.join(",")
            );
            pairs(&json::parse(&t).unwrap())
        };
        let s = table("[0, 1000000, 0]", "[2, 1000000, 500000]");
        assert!(
            s.contains("| in: w + ... + z (4 parts) | in: r | 2 | 2.5 | 0.9 | 13.0 |"),
            "{s}"
        );
        assert_eq!(table("", ""), "");
    }

    #[test]
    fn budgets_hold_or_name_what_is_over() {
        let text = "# a comment\n\
            config\tl4\tqwen4_traced_generation\tnone\tTT_QWEN4_LAYERS=4 TT_GEN_PREFIXES=\n\
            config\tl8\tqwen4_traced_generation\tnone\tTT_QWEN4_LAYERS=8\n\
            max\tl4\tStep(64)\tentries\t1000\n\
            max\tl4\tStep(64)\trefusals\t0\n\
            max\tl4\tStep(64)\tnot_a_field\t1\n\
            growth\tl4\tl8\tStep(64)\tentries\t1.2\n";
        let lines = super::parse_budgets(text).unwrap();
        assert_eq!(lines.len(), 6);
        assert_eq!(
            lines[0],
            super::BudgetLine::Config {
                name: "l4".into(),
                test: "qwen4_traced_generation".into(),
                blocks: "none".into(),
                env: vec![
                    ("TT_QWEN4_LAYERS".into(), "4".into()),
                    ("TT_GEN_PREFIXES".into(), String::new())
                ],
            }
        );
        let plan = |entries: u64, refused: bool| {
            let notes = if refused {
                r#"[{"kind": "capture refused: crowded, spread", "detail": "x"}]"#
            } else {
                "[]"
            };
            json::parse(&format!(
                r#"{{"traces": [{{"trace": "Step(64)", "entries": {entries}, "notes": {notes}}}]}}"#
            ))
            .unwrap()
        };
        let only = |lines: &[super::BudgetLine], keep: &[usize]| -> Vec<super::BudgetLine> {
            keep.iter().map(|&i| lines[i].clone()).collect()
        };
        let plans =
            |a: Json, b: Json| BTreeMap::from([("l4".to_string(), a), ("l8".to_string(), b)]);
        // Within the limit, no refusal, growth 1.1x: holds.
        let (_, ok) = super::check_budgets(
            &only(&lines, &[2, 3, 5]),
            &plans(plan(1000, false), plan(1100, false)),
        );
        assert!(ok);
        // One entry over: fails, and says so.
        let (table, ok) = super::check_budgets(
            &only(&lines, &[2]),
            &plans(plan(1001, false), plan(1, false)),
        );
        assert!(!ok && table.contains("**over**"), "{table}");
        // A refused capture counts.
        let (_, ok) =
            super::check_budgets(&only(&lines, &[3]), &plans(plan(10, true), plan(1, false)));
        assert!(!ok);
        // A metric the plan doesn't have fails rather than passing silently.
        let (table, ok) =
            super::check_budgets(&only(&lines, &[4]), &plans(plan(10, false), plan(1, false)));
        assert!(!ok && table.contains("missing"), "{table}");
        // Doubling with the layers breaks the growth rule.
        let (table, ok) = super::check_budgets(
            &only(&lines, &[5]),
            &plans(plan(1000, false), plan(2000, false)),
        );
        assert!(!ok && table.contains("**grows**"), "{table}");
        // A malformed line is refused with its number.
        assert!(super::parse_budgets("max\tl4\tStep(64)\tentries\tlots")
            .unwrap_err()
            .contains("line 1"));
    }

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
    fn nnls_ends_on_collinear_columns() {
        // Two equal columns (a class whose entries and mover entries rise together) and an
        // intercept: the fit still ends, and fits.
        let rows: Vec<Vec<f64>> = (0..20).map(|i| vec![1.0, i as f64, i as f64]).collect();
        let b: Vec<f64> = (0..20).map(|i| 5.0 + 3.0 * i as f64).collect();
        let x = nnls(&rows, &b, 3);
        assert!(
            (x[0] - 5.0).abs() < 1e-6 && (x[1] + x[2] - 3.0).abs() < 1e-6,
            "{x:?}"
        );
    }

    #[test]
    fn ops_join_by_sequence_across_a_merge_and_a_sampled_window() {
        // The profiled build merged `b` into `a` (one op fewer, every later index one less) and
        // sampled only from `c` on: the common ops still pair in order.
        let plan = ["a", "b", "c", "d", "c", "e"];
        let profile = ["a + b", "c", "d", "c", "e"];
        assert_eq!(align(&plan, &profile), vec![(2, 1), (3, 2), (4, 3), (5, 4)]);
        assert_eq!(align::<&str>(&[], &profile), vec![]);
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
