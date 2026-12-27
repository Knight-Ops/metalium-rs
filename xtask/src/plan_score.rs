//! `cargo xtask plan-score`: how far a plan's estimates are from a card, class of op by class of op,
//! and whether a model of the cost does better on the changes the last one got wrong.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::json::Json;
use crate::plan::{
    align, arg, class_features, cost_classes, op_class, profile_ops, traces, FEATURES,
};

pub const USAGE: &str = "\
usage: cargo xtask plan-score --plan <dir> --profile <dir> [model] [--record]
       cargo xtask plan-score --misses [--pair <name>=<plan before>,<plan after>]... [model]

  The first: a plan's estimates against a card's profile of the same build, by trace and by class
  of op. --record keeps each trace's error with the model (in the fit's file, or in
  xtask/plan-checks.tsv for the prior), so that `plan` can say what its estimate was checked at.

  The second: the changes past estimates got wrong (xtask/plan-misses.tsv), and what the model says
  of those whose two plans are named. A new model must come nearer on them.

  [model]: the one the plan was made with, or --model-of <plan> (the one another plan was made
  with: a plan of an older build scored by today's prior), or --cost <file> (a plan-fit file); then
  --set <name>=<value>,... (the prior with coefficients changed: op_us, <core>.<kind> and
  <core>.steps (b.read, nc.write, b.steps, ...), soft.<kind> (rearranged, copied, picked, laid,
  filled), card_kb_us, unit_kb_us, l1_kb_us, peak_tflops,
  sfpu_tflops; a
  plan made before 2026-12-22 priced entries alike: op_us, move_us, entry_us, barrier_us,
  unit_gbps, card_read_gbps, card_write_gbps, peak_tflops).";

/// The kinds of entry slot a plan counts (`tt_kernels::profile_mode::entries::Kind`'s names).
const SLOT_KINDS: [&str; 11] = [
    "read", "write", "l1", "copy", "record", "credit", "kernel", "wait", "pair", "program", "other",
];

/// What core B works through value by value, which a plan counts apart
/// (`tt_kernels::profile_mode::mover::Soft`'s names), priced `soft.<name>`.
const SOFT_KINDS: [&str; 5] = ["rearranged", "copied", "picked", "laid", "filled"];

/// Where the prior's checks, and the changes estimates missed, are kept.
const CHECKS: &str = "xtask/plan-checks.tsv";
const MISSES: &str = "xtask/plan-misses.tsv";

/// A model of an op's cost: `tt_tests::plan::CostModel`'s, from what a plan says of it.
#[derive(Clone, Debug, PartialEq)]
pub enum Model {
    /// The prior's coefficients by name.
    Prior(BTreeMap<String, f64>),
    /// A fit's classes, and its file.
    Fitted(PathBuf, BTreeMap<String, [f64; FEATURES]>),
}

impl Model {
    /// The prior from a plan's `cost_model` line (`prior: op_us 1.07, b.read 0.213, ..`, or before
    /// 2026-12-22 one price an entry, `prior: op_us 23.5, move_us 0.19, entry_us 0.33, ..`).
    fn prior(text: &str) -> Result<Model, String> {
        let mut c = BTreeMap::new();
        for pair in text.strip_prefix("prior: ").unwrap_or("").split(", ") {
            if let Some((name, v)) = pair.split_once(' ') {
                c.insert(
                    name.to_string(),
                    v.parse().map_err(|_| format!("`{pair}`: a number"))?,
                );
            }
        }
        let needs: &[&str] = if c.contains_key("entry_us") {
            // Earlier plans' priors had no cost an op or a move.
            for (name, missing) in [("op_us", 0.0), ("move_us", 0.0)] {
                c.entry(name.to_string()).or_insert(missing);
            }
            &[
                "entry_us",
                "barrier_us",
                "unit_gbps",
                "card_read_gbps",
                "card_write_gbps",
                "peak_tflops",
            ]
        } else {
            &[
                "op_us",
                "card_kb_us",
                "unit_kb_us",
                "l1_kb_us",
                "peak_tflops",
            ]
        };
        for &name in needs {
            if !c.contains_key(name) {
                return Err(format!("the plan's cost model gives no {name}: `{text}`"));
            }
        }
        Ok(Model::Prior(c))
    }

    /// The model the options name, or the one `plan` was made with.
    fn of(args: &[String], plan: Option<&Json>) -> Result<Model, String> {
        if let Some(file) = arg(args, "--cost") {
            return Model::fitted(Path::new(&file));
        }
        let other = match arg(args, "--model-of") {
            Some(dir) => Some(crate::plan::read_plan(Path::new(&dir))?),
            None => None,
        };
        let made = other
            .as_ref()
            .or(plan)
            .map_or("", |p| p.get("cost_model").str());
        if !made.starts_with("prior") && arg(args, "--set").is_none() {
            let file = made.split(": ").next().unwrap_or("");
            return Model::fitted(Path::new(file));
        }
        let mut m = Model::prior(made)?;
        if let (Some(set), Model::Prior(c)) = (arg(args, "--set"), &mut m) {
            for pair in set.split(',') {
                let (name, v) = pair
                    .split_once('=')
                    .ok_or_else(|| format!("--set {pair}: <name>=<value>"))?;
                // A slot the prior prices at nothing is not written in its line.
                let slot_kind = !c.contains_key("entry_us")
                    && name.split_once('.').is_some_and(|(core, kind)| {
                        (["b", "nc"].contains(&core)
                            && (kind == "steps" || SLOT_KINDS.contains(&kind)))
                            || (core == "soft" && SOFT_KINDS.contains(&kind))
                    });
                if slot_kind {
                    c.entry(name.to_string()).or_insert(0.0);
                }
                let slot = c
                    .get_mut(name)
                    .ok_or_else(|| format!("--set {name}: the prior has no such coefficient"))?;
                *slot = v.parse().map_err(|_| format!("--set {pair}: a number"))?;
            }
        }
        Ok(m)
    }

    fn fitted(file: &Path) -> Result<Model, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let classes = cost_classes(&text).map_err(|e| format!("{}: {e}", file.display()))?;
        Ok(Model::Fitted(file.to_path_buf(), classes))
    }

    /// Its name with all it was made of: two priors of other coefficients are two models.
    pub fn name(&self) -> String {
        match self {
            Model::Prior(c) => {
                let c: Vec<String> = c.iter().map(|(n, v)| format!("{n} {v}")).collect();
                format!("prior: {}", c.join(", "))
            }
            Model::Fitted(file, classes) => {
                format!("fit: {} ({} classes)", file.display(), classes.len())
            }
        }
    }

    /// An op's estimate, us: as `tt_tests::plan::CostModel::op_us`.
    pub fn op_us(&self, op: &Json) -> f64 {
        let n = |k: &str| op.get(k).num();
        match self {
            Model::Fitted(_, classes) => {
                let c = classes
                    .get(op_class(op.get("what").str()))
                    .unwrap_or(&classes["*"]);
                class_features(op).iter().zip(c).map(|(f, c)| f * c).sum()
            }
            Model::Prior(c) if !c.contains_key("entry_us") => {
                // Each entry slot on the busiest unit by its core and kind, and each step a core
                // takes beyond them; the longest of those, the bytes and the arithmetic.
                let load = op.get("load");
                let kinds = load.get("kinds_busiest");
                let mut entries = 0.0;
                for core in ["b", "nc"] {
                    let mut slots = 0.0;
                    if let Json::Obj(k) = kinds.get(core) {
                        for (kind, n) in k {
                            slots += n.num();
                            entries += n.num() * c.get(&format!("{core}.{kind}")).unwrap_or(&0.0);
                        }
                    }
                    let run = load.get(&format!("{core}_run")).arr();
                    let beyond = (run.get(1).map_or(0.0, Json::num) - slots).max(0.0);
                    entries += beyond * c.get(&format!("{core}.steps")).unwrap_or(&0.0);
                }
                // Core B's work value by value, on the unit with the most of each (a plan before
                // 2026-12-22 counted none).
                for kind in SOFT_KINDS {
                    let most = load
                        .get("soft")
                        .get(kind)
                        .arr()
                        .get(1)
                        .map_or(0.0, Json::num);
                    entries += most * c.get(&format!("soft.{kind}")).unwrap_or(&0.0);
                }
                let bytes = c["card_kb_us"] * (n("gddr_read") + n("gddr_write")) / 1e3
                    + c["unit_kb_us"] * n("unit_bytes_busiest") / 1e3
                    + c["l1_kb_us"] * n("l1_bytes_busiest") / 1e3;
                // A plan before 2026-12-22 counted no SFPU FLOPs apart: all at the peak.
                let sfpu = n("sfpu_flops").min(n("flops"));
                let compute = (n("flops") - sfpu) / (c["peak_tflops"] * 1e6)
                    + c.get("sfpu_tflops").map_or(0.0, |r| sfpu / (r * 1e6));
                c["op_us"] + entries.max(bytes).max(compute)
            }
            Model::Prior(c) => {
                let unit = c["move_us"] * n("moves_busiest")
                    + n("unit_bytes_busiest") / (c["unit_gbps"] * 1e3);
                let card = n("gddr_read") / (c["card_read_gbps"] * 1e3)
                    + n("gddr_write") / (c["card_write_gbps"] * 1e3);
                c["op_us"]
                    + c["entry_us"] * n("entries_busiest")
                    + if op.get("barrier") == &Json::Bool(true) {
                        c["barrier_us"]
                    } else {
                        0.0
                    }
                    + unit.max(card)
                    + n("flops") / (c["peak_tflops"] * 1e6)
            }
        }
    }
}

/// Measured against estimated, over some ops.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Score {
    ops: usize,
    card: f64,
    est: f64,
    /// Each op's distance, summed: errors that cancel in `est - card` do not in it.
    off: f64,
}

impl Score {
    fn add(&mut self, card: f64, est: f64) {
        self.ops += 1;
        self.card += card;
        self.est += est;
        self.off += (est - card).abs();
    }

    fn error(&self) -> f64 {
        100.0 * (self.est - self.card) / self.card.max(1e-9)
    }

    fn cells(&self) -> String {
        format!(
            "{} | {:.0} | {:.0} | {:+.0} | {:+.1} | {:.1}",
            self.ops,
            self.card,
            self.est,
            self.est - self.card,
            self.error(),
            100.0 * self.off / self.card.max(1e-9)
        )
    }
}

const HEAD: &str = "ops | card us | estimate us | estimate less card | error % | off by an op, %";

/// The size of work a trace's estimate is checked at: its kind and rows (`Chunk { c: 128`), not its
/// cache's length.
fn size(trace: &str) -> &str {
    trace.split(", len").next().unwrap_or(trace)
}

/// One kept check: the model, the trace, its ops joined of all, and the error in per cent.
#[derive(Clone, Debug, PartialEq)]
struct Check {
    model: String,
    trace: String,
    joined: usize,
    ops: usize,
    error: f64,
}

/// `checked<TAB>model<TAB>trace<TAB>joined<TAB>ops<TAB>error`, after a fit file's `# `.
fn checks(text: &str) -> Vec<Check> {
    text.lines()
        .filter_map(|l| l.trim_start_matches("# ").strip_prefix("checked\t"))
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Some(Check {
                model: f.first()?.to_string(),
                trace: f.get(1)?.to_string(),
                joined: f.get(2)?.parse().ok()?,
                ops: f.get(3)?.parse().ok()?,
                error: f.get(4)?.parse().ok()?,
            })
        })
        .collect()
}

/// What is known of an estimate of `trace` by `model`: its error where a card checked it at this
/// size, or that none did, and where it was checked instead.
fn known(checks: &[Check], model: &str, trace: &str) -> String {
    let of = |c: &Check| {
        format!(
            "{:+.1}% on {} ({} of {} ops)",
            c.error, c.trace, c.joined, c.ops
        )
    };
    let mine: Vec<&Check> = checks.iter().filter(|c| c.model == model).collect();
    let here: Vec<String> = mine
        .iter()
        .filter(|c| size(&c.trace) == size(trace))
        .map(|c| of(c))
        .collect();
    if !here.is_empty() {
        return format!("checked at this size: {}", here.join("; "));
    }
    let mut s = "not checked at this size".to_string();
    if !mine.is_empty() {
        let there: Vec<String> = mine.iter().map(|c| of(c)).collect();
        s += &format!(" (elsewhere: {})", there.join("; "));
    }
    s
}

/// For a plan's summary: which model made its estimates and what each was checked at.
pub fn trust(plan: &Json) -> String {
    let made = plan.get("cost_model").str();
    let (model, file) = if made.starts_with("prior") {
        let Ok(m) = Model::prior(made) else {
            return String::new();
        };
        (m.name(), PathBuf::from(CHECKS))
    } else {
        let file = PathBuf::from(made.split(": ").next().unwrap_or(""));
        match Model::fitted(&file) {
            Ok(m) => (m.name(), file),
            Err(_) => return format!("\nEstimates by {made}, whose file is not here.\n"),
        }
    };
    let kept = checks(&std::fs::read_to_string(file).unwrap_or_default());
    let mut s = format!("\nEstimates (`est us`) by the {model}.\n\n");
    for t in plan.get("traces").arr() {
        let trace = t.get("trace").str();
        s += &format!("- {trace}: {}.\n", known(&kept, &model, trace));
    }
    s
}

/// The report of `plan` against `profile` by `model`, and each trace's check.
fn score(
    plan: &BTreeMap<String, Json>,
    profile: &BTreeMap<String, Vec<crate::plan::ProfiledOp>>,
    model: &Model,
) -> (String, Vec<Check>) {
    let mut kept = Vec::new();
    let mut classes: BTreeMap<&str, Score> = BTreeMap::new();
    let mut unseen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_trace = String::new();
    for (name, t) in plan {
        let mut ops: Vec<&Json> = t.get("op_rows").arr().iter().collect();
        ops.sort_by_key(|o| o.get("index").num() as u64);
        let prof = profile.get(name).map_or(&[][..], Vec::as_slice);
        let a: Vec<(&str, &str)> = ops
            .iter()
            .map(|o| (o.get("label").str(), o.get("what").str()))
            .collect();
        let b: Vec<(&str, &str)> = prof
            .iter()
            .map(|p| (p.label.as_str(), p.what.as_str()))
            .collect();
        let mut all = Score::default();
        let mut hit = vec![false; ops.len()];
        for (i, j) in align(&a, &b) {
            hit[i] = true;
            let est = model.op_us(ops[i]);
            all.add(prof[j].span_us, est);
            classes
                .entry(op_class(a[i].1))
                .or_default()
                .add(prof[j].span_us, est);
        }
        for (o, _) in a.iter().zip(&hit).filter(|(_, h)| !**h) {
            *unseen.entry(op_class(o.1)).or_default() += 1;
        }
        if all.ops == 0 {
            by_trace += &format!(
                "| {name} | {} | not in the profile | | | | | |\n",
                ops.len()
            );
            continue;
        }
        by_trace += &format!("| {name} | {} | {} |\n", ops.len(), all.cells());
        kept.push(Check {
            model: model.name(),
            trace: name.clone(),
            joined: all.ops,
            ops: ops.len(),
            error: (all.error() * 10.0).round() / 10.0,
        });
    }
    let mut out = format!(
        "Model: {}.\n\nOnly ops the profile sampled and the plan has too are compared: `ops` of the \
         plan's. `off by an op`: each op's distance from the card, summed, so errors that cancel \
         in the total still show.\n\n\
         | trace | plan ops | {HEAD} |\n|---|--:|--:|--:|--:|--:|--:|--:|\n{by_trace}\n\
         | class | {HEAD} |\n|---|--:|--:|--:|--:|--:|--:|\n",
        model.name()
    );
    let mut by: Vec<(&&str, &Score)> = classes.iter().collect();
    by.sort_by(|a, b| b.1.off.total_cmp(&a.1.off));
    for (c, s) in by {
        out += &format!("| {c} | {} |\n", s.cells());
    }
    unseen.retain(|c, _| !classes.contains_key(c));
    if !unseen.is_empty() {
        let u: Vec<String> = unseen.iter().map(|(c, n)| format!("{c} ({n})")).collect();
        out += &format!(
            "\nClasses of the plan the profile timed no op of, so nothing is known of their \
             estimates: {}.\n",
            u.join(", ")
        );
    }
    (out, kept)
}

/// A change whose estimate missed: `name<TAB>unit<TAB>measured<TAB>predicted low<TAB>predicted
/// high<TAB>what`.
#[derive(Clone, Debug, PartialEq)]
struct Miss {
    name: String,
    unit: String,
    measured: f64,
    predicted: [f64; 2],
    what: String,
}

fn misses(text: &str) -> Result<Vec<Miss>, String> {
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            let [name, unit, m, lo, hi, what] = f[..] else {
                return Err(format!("`{l}`: six fields"));
            };
            let n = |v: &str| v.parse::<f64>().map_err(|_| format!("`{l}`: `{v}`"));
            Ok(Miss {
                name: name.into(),
                unit: unit.into(),
                measured: n(m)?,
                predicted: [n(lo)?, n(hi)?],
                what: what.into(),
            })
        })
        .collect()
}

impl Miss {
    /// How far `[lo, hi]` lies from what was measured: nothing where it holds it.
    fn off(&self, [lo, hi]: [f64; 2]) -> f64 {
        (lo - self.measured).max(self.measured - hi).max(0.0)
    }
}

/// The misses, and the model's say on those in `now` (name to its predicted change).
fn misses_table(misses: &[Miss], now: &BTreeMap<String, f64>) -> String {
    let mut s = String::from(
        "| change | unit | measured | predicted then | off by | this model | off by | nearer |\n\
         |---|---|--:|--:|--:|--:|--:|---|\n",
    );
    for m in misses {
        let [lo, hi] = m.predicted;
        let then = if lo == hi {
            format!("{lo:+.1}")
        } else {
            format!("{lo:+.1} to {hi:+.1}")
        };
        let off = m.off(m.predicted);
        let new = now
            .get(&m.name)
            .map_or("no plans named | | ".to_string(), |&p| {
                let o = m.off([p, p]);
                format!("{p:+.1} | {o:.1} | {}", if o < off { "yes" } else { "NO" })
            });
        s += &format!(
            "| {} ({}) | {} | {:+.1} | {then} | {off:.1} | {new} |\n",
            m.name, m.what, m.unit, m.measured
        );
    }
    s
}

/// The change, in per cent or in ms, `model` gives from plan `a` to plan `b`: their chunk trace's, or
/// for a miss whose name ends in `decode`, their step's.
fn change(a: &Path, b: &Path, model: &Model, miss: &Miss) -> Result<f64, String> {
    let kind = if miss.name.ends_with("decode") {
        "Step"
    } else {
        "Chunk"
    };
    let of = |dir: &Path| -> Result<f64, String> {
        traces(dir)?
            .iter()
            .find(|(n, _)| n.starts_with(kind))
            .map(|(_, t)| t.get("op_rows").arr().iter().map(|o| model.op_us(o)).sum())
            .ok_or_else(|| format!("{}: no {kind} trace", dir.display()))
    };
    let (x, y) = (of(a)?, of(b)?);
    Ok(match miss.unit.as_str() {
        "%" => 100.0 * (y - x) / x,
        _ => (y - x) / 1e3,
    })
}

/// `cargo xtask plan-score`.
pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(USAGE.into());
    }
    let has = |name: &str| args.iter().any(|a| a == name);
    if has("--misses") {
        let text = std::fs::read_to_string(MISSES).map_err(|e| format!("{MISSES}: {e}"))?;
        let misses = misses(&text).map_err(|e| format!("{MISSES}: {e}"))?;
        let mut now = BTreeMap::new();
        for (i, _) in args.iter().enumerate().filter(|(_, a)| *a == "--pair") {
            let pair = args.get(i + 1).ok_or(USAGE)?;
            let (name, plans) = pair.split_once('=').ok_or(USAGE)?;
            let (a, b) = plans.split_once(',').ok_or(USAGE)?;
            let miss = misses
                .iter()
                .find(|m| m.name == name)
                .ok_or_else(|| format!("{MISSES} has no change `{name}`"))?;
            let made = crate::plan::read_plan(Path::new(a))?;
            let model = Model::of(&args, Some(&made))?;
            println!("{name}: by the {}", model.name());
            now.insert(
                name.to_string(),
                change(Path::new(a), Path::new(b), &model, miss)?,
            );
        }
        print!("{}", misses_table(&misses, &now));
        return Ok(());
    }
    let plan = PathBuf::from(arg(&args, "--plan").ok_or(USAGE)?);
    let profile = PathBuf::from(arg(&args, "--profile").ok_or(USAGE)?);
    let model = Model::of(&args, Some(&crate::plan::read_plan(&plan)?))?;
    let (out, kept) = score(&traces(&plan)?, &profile_ops(&profile)?, &model);
    print!("{out}");
    if kept.is_empty() {
        return Err("no op of the plan is in the profile: is it of the same build?".into());
    }
    if has("--record") {
        let (file, mark) = match &model {
            Model::Prior(_) => (PathBuf::from(CHECKS), ""),
            Model::Fitted(f, _) => (f.clone(), "# "),
        };
        let mut text = std::fs::read_to_string(&file).unwrap_or_default();
        for c in kept {
            text += &format!(
                "{mark}checked\t{}\t{}\t{}\t{}\t{}\n",
                c.model, c.trace, c.joined, c.ops, c.error
            );
        }
        std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))?;
        println!("\nrecorded in {}", file.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ProfiledOp;

    const PRIOR: &str = "prior: op_us 23.5, move_us 0.19, entry_us 0.33, barrier_us 1.5, \
                         unit_gbps 81.4, card_read_gbps 487, card_write_gbps 389, peak_tflops 663";

    fn op(index: usize, what: &str, entries: u64) -> String {
        format!(
            "{{\"index\": {index}, \"label\": \"l\", \"what\": \"{what}\", \"barrier\": true, \
             \"entries_busiest\": {entries}, \"moves_busiest\": 0, \"unit_bytes_busiest\": 0, \
             \"gddr_read\": 0, \"gddr_write\": 0, \"flops\": 0}}"
        )
    }

    fn plan(ops: &[String]) -> BTreeMap<String, Json> {
        let t = format!("{{\"op_rows\": [{}]}}", ops.join(", "));
        [(
            "Chunk { c: 256, len: 2048 }".into(),
            crate::json::parse(&t).unwrap(),
        )]
        .into()
    }

    /// The prior is read back from what a plan says of it, an op costs what the plan's model says,
    /// and a coefficient can be changed but not made up.
    #[test]
    fn the_prior_is_the_plans_own() {
        let m = Model::prior(PRIOR).unwrap();
        let o = crate::json::parse(&op(0, "x", 100)).unwrap();
        assert!((m.op_us(&o) - (23.5 + 33.0 + 1.5)).abs() < 1e-9);
        let doc = crate::json::parse(&format!("{{\"cost_model\": \"{PRIOR}\"}}")).unwrap();
        let args = |s: &str| ["--set", s].map(String::from).to_vec();
        let less = Model::of(&args("op_us=4.67"), Some(&doc)).unwrap();
        assert!((less.op_us(&o) - (4.67 + 33.0 + 1.5)).abs() < 1e-9);
        assert_ne!(less.name(), m.name());
        assert!(Model::of(&args("nothing=1"), Some(&doc)).is_err());
        assert!(Model::prior("prior: entry_us 0.33").is_err());
    }

    /// Today's prior prices an op's entries by core and kind, a record's expansion by its steps,
    /// and takes the longest of them, its bytes and its arithmetic; a slot it prices at nothing can
    /// be set, a made-up kind cannot.
    #[test]
    fn the_prior_prices_entries_by_kind() {
        let prior = "prior: op_us 1, b.read 0.2, b.credit 2.5, b.steps 0.1, nc.write 0.3, \
                     nc.steps 0, card_kb_us 0.002, unit_kb_us 0.05, l1_kb_us 0.07, peak_tflops 663";
        let m = Model::prior(prior).unwrap();
        let o = crate::json::parse(
            "{\"gddr_read\": 1000000, \"gddr_write\": 0, \"unit_bytes_busiest\": 0, \
             \"l1_bytes_busiest\": 0, \"flops\": 0, \"load\": {\"b_run\": [0, 1510, 0], \
             \"nc_run\": [0, 10, 0], \"kinds_busiest\": {\"b\": {\"read\": 1000, \"credit\": 10}, \
             \"nc\": {\"write\": 10}}}}",
        )
        .unwrap();
        // 1,000 reads, 10 credits, 500 steps beyond them; 10 writes: 200 + 25 + 50 + 3 us.
        assert!(
            (m.op_us(&o) - (1.0 + 278.0)).abs() < 1e-9,
            "{}",
            m.op_us(&o)
        );
        let doc = crate::json::parse(&format!("{{\"cost_model\": \"{prior}\"}}")).unwrap();
        let args = |s: &str| ["--set", s].map(String::from).to_vec();
        let bytes = Model::of(
            &args("b.read=0,b.credit=0,b.steps=0,nc.write=0"),
            Some(&doc),
        )
        .unwrap();
        assert!((bytes.op_us(&o) - (1.0 + 2.0)).abs() < 1e-9);
        assert!(Model::of(&args("b.record=1"), Some(&doc)).is_ok());
        assert!(Model::of(&args("b.nothing=1"), Some(&doc)).is_err());
        // 40 tiles transposed as they are read on the unit with the most, at 7.5 us each.
        let mut transposed = o.clone();
        if let Json::Obj(top) = &mut transposed {
            if let Some(Json::Obj(load)) = top.get_mut("load") {
                let soft = crate::json::parse("{\"rearranged\": [80, 40, 20]}").unwrap();
                load.insert("soft".into(), soft);
            }
        }
        let soft = Model::of(&args("soft.rearranged=7.5"), Some(&doc)).unwrap();
        assert!((soft.op_us(&transposed) - m.op_us(&o) - 300.0).abs() < 1e-9);
        assert!(Model::of(&args("soft.nothing=1"), Some(&doc)).is_err());
        assert!(Model::prior("prior: op_us 1, b.read 0.2").is_err());
    }

    /// Two classes off in opposite ways: the trace's error cancels, the classes' do not, and a
    /// class the profile never timed is named.
    #[test]
    fn errors_that_cancel_still_show_by_class() {
        let plan = plan(&[op(0, "a + z", 0), op(1, "b", 0), op(2, "c", 0)]);
        let timed = |index, what: &str, span_us| ProfiledOp {
            index,
            label: "l".into(),
            what: what.into(),
            span_us,
        };
        let profile = [(
            "Chunk { c: 256, len: 2048 }".to_string(),
            vec![timed(0, "a + z", 5.0), timed(1, "b", 45.0)],
        )]
        .into();
        let (out, kept) = score(&plan, &profile, &Model::prior(PRIOR).unwrap());
        assert!(
            out.contains("| 3 | 2 | 50 | 50 | +0 | +0.0 | 80.0 |"),
            "{out}"
        );
        assert!(out.contains("| a | 1 | 5 | 25 | +20 | +400.0 |"), "{out}");
        assert!(out.contains("| b | 1 | 45 | 25 | -20 | -44.4 |"), "{out}");
        assert!(out.contains("timed no op of, so nothing is known of their estimates: c (1)"));
        assert_eq!((kept[0].joined, kept[0].ops, kept[0].error), (2, 3, 0.0));
    }

    /// A check holds for its model and its rows only: another chunk size, or the prior with one
    /// coefficient changed, has not been checked.
    #[test]
    fn a_check_holds_at_its_size_and_for_its_model() {
        let text = "# notes\n# checked\tm\tChunk { c: 16, len: 64 }\t40\t50\t-3.5\n\
                    checked\tm2\tChunk { c: 256, len: 64 }\t1\t2\t9\n";
        let c = checks(text);
        assert_eq!(c.len(), 2);
        let k = known(&c, "m", "Chunk { c: 16, len: 2048 }");
        assert_eq!(
            k,
            "checked at this size: -3.5% on Chunk { c: 16, len: 64 } (40 of 50 ops)"
        );
        let k = known(&c, "m", "Chunk { c: 256, len: 2048 }");
        assert!(
            k.starts_with("not checked at this size (elsewhere: -3.5%"),
            "{k}"
        );
        assert_eq!(known(&c, "m3", "Step(64)"), "not checked at this size");
    }

    /// The kept changes parse, and a model is nearer only where it is nearer.
    #[test]
    fn a_new_model_is_held_to_the_known_misses() {
        let kept = misses(include_str!("../plan-misses.tsv")).unwrap();
        assert!(kept.len() >= 4);
        let m = Miss {
            name: "n".into(),
            unit: "%".into(),
            measured: 4.3,
            predicted: [-1.9, -1.6],
            what: "w".into(),
        };
        assert!((m.off(m.predicted) - 5.9).abs() < 1e-9);
        assert_eq!(m.off([4.0, 5.0]), 0.0);
        let table = |p: f64| misses_table(std::slice::from_ref(&m), &[("n".to_string(), p)].into());
        assert!(
            table(2.0).contains("| +2.0 | 2.3 | yes |"),
            "{}",
            table(2.0)
        );
        assert!(table(-3.0).contains("| -3.0 | 7.3 | NO |"));
        assert!(misses_table(std::slice::from_ref(&m), &BTreeMap::new()).contains("no plans named"));
    }
}
