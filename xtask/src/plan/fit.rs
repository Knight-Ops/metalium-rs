//! `cargo xtask plan-fit`: the plan's cost estimate fitted to a card profile.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::nnls::{nnls, nnls_at_most, MOST_COLUMNS};
use super::profiled::{
    align, class_features, op_class, profile_ops, profile_walls, ProfiledOp, FEATURES,
};
use super::traces;
use crate::cli::{Args, Command};
use crate::json::{Json, Reading};

pub const COMMAND: Command = Command {
    name: "plan-fit",
    takes: 0..=0,
    valued: &["--plan", "--profile", "--out", "--terms"],
    bare: &[],
    help: Some(USAGE),
};

const USAGE: &str = "\
usage: cargo xtask plan-fit --plan <dir> --profile <dir> [--out <file>] [--terms <n>]

  Fits the plan's cost estimate to a card profile. Each trace's ops in the plan
  (target/plan/<run>/<trace>.json) are joined with the profile's (target/silicon/
  profile/<run>/<test>/chip*/ops.tsv) by sequence: the longest common subsequence
  of their (label, what), since a profiled build merges barriers a little
  differently and a profile samples windows of a trace. Each op class (its first
  list's name) is fitted by itself, its median span against 1, its entries on the
  busiest unit's stream, its KB through GDDR and L1 to L1 on the busiest unit,
  its MFLOPs, and its mover entries (PAIR reads and writes), entry slots and
  in-L1 copy entries on the busiest unit,
  by non-negative least squares, of at most --terms of them (default all);
  every op pooled is the fallback (class `*`). Writes the classes as TT_PLAN_COST reads them (default <plan>/cost.txt)
  and prints the joins, each trace's sums (card, fit, the plan's estimate) and the
  classes the fit misses most. The plan must be of the profiled build (commit,
  knobs, topology). Reads the profile only.";

/// One plan op joined with its profiled span.
struct Joined<'a> {
    trace: &'a str,
    class: &'a str,
    op: &'a Json,
    span_us: f64,
}

/// `cargo xtask plan-fit`.
pub fn fit(args: &Args) -> Result<(), String> {
    let plan = PathBuf::from(args.need("--plan")?);
    let profile = PathBuf::from(args.need("--profile")?);
    let out = args
        .get("--out")
        .map_or_else(|| plan.join("cost.txt"), PathBuf::from);
    let terms: usize = args.number("--terms")?.unwrap_or(FEATURES);
    let profiled = profile_ops(&profile)?;
    let plan_traces = traces(&plan)?;
    let walls = profile_walls(&profile)?;
    let (joins, mut report) = join(&plan_traces, &profiled);
    let joined = &joins.joined;
    if joined.len() < 5 {
        return Err(format!(
            "{} ops of the plan joined the profile: the plan must be of the profiled build \
             (its traces named alike, its ops in the same order)\n{report}",
            joined.len()
        ));
    }
    let model = Model::of(joined, terms);
    let mut text = format!(
        "# cargo xtask plan-fit --plan {} --profile {}\n{}",
        plan.display(),
        profile.display(),
        model.text(joined)
    );
    let (costs, beyond) = beyond_the_fit(&joins, &model, &walls)?;
    text += &costs;
    std::fs::write(&out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
    report += &sums(joined, &model.estimates);
    if !beyond.is_empty() {
        report += "\n| trace | median replay us | measured spans us | unmeasured ops | left for unmeasured classes us |\n|---|--:|--:|--:|--:|\n";
        report += &beyond;
    }
    print!("{text}\n{report}");
    println!("\nwritten to {} (TT_PLAN_COST={0})", out.display());
    Ok(())
}

/// A plan's ops joined with a profile's.
struct Joins<'a> {
    joined: Vec<Joined<'a>>,
    /// Each trace's ops no replay measured (an op of more stamps than a window holds overflows
    /// every window it is in: a QSA top-k's sort).
    unmeasured: BTreeMap<&'a str, Vec<&'a Json>>,
}

/// Join each trace's ops by sequence, and a table of how many did.
fn join<'a>(
    plan: &'a BTreeMap<String, Json>,
    profiled: &BTreeMap<String, Vec<ProfiledOp>>,
) -> (Joins<'a>, String) {
    let mut joined: Vec<Joined<'_>> = Vec::new();
    let mut unmeasured: BTreeMap<&str, Vec<&Json>> = BTreeMap::new();
    let mut report =
        String::from("| trace | plan ops | profiled ops | joined |\n|---|--:|--:|--:|\n");
    for (name, t) in plan {
        let mut ops: Vec<&Json> = t["op_rows"].arr().iter().collect();
        ops.sort_by_key(|o| o["index"].num() as u64);
        let prof = profiled.get(name).map_or(&[][..], Vec::as_slice);
        let a: Vec<(&str, &str)> = ops
            .iter()
            .map(|o| (o["label"].str(), o["what"].str()))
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
                class: op_class(ops[i]["what"].str()),
                op: ops[i],
                span_us: prof[j].span_us,
            });
        }
    }
    (Joins { joined, unmeasured }, report)
}

/// The estimate of `op` by the coefficients `x`, us.
fn predict(x: &[f64], op: &Json) -> f64 {
    class_features(op).iter().zip(x).map(|(f, c)| f * c).sum()
}

/// A class as TT_PLAN_COST reads it.
fn class_line(name: &str, x: &[f64]) -> String {
    format!(
        "class {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {name}\n",
        x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
    )
}

/// The coefficients fitted.
struct Model<'a> {
    /// Of every op together, for the classes the profile did not see.
    pooled: Vec<f64>,
    /// Of each class by itself, with how many ops it was fitted to.
    classes: BTreeMap<&'a str, (Vec<f64>, usize)>,
    /// Each joined op's estimate by its class, us.
    estimates: Vec<f64>,
}

impl<'a> Model<'a> {
    /// `terms`: the most coefficients of a class that are not zero.
    fn of(joined: &[Joined<'a>], terms: usize) -> Self {
        let fit_of = |ops: &[&Joined<'_>]| -> Vec<f64> {
            let a: Vec<Vec<f64>> = ops.iter().map(|j| class_features(j.op).to_vec()).collect();
            let b: Vec<f64> = ops.iter().map(|j| j.span_us).collect();
            nnls_at_most(&a, &b, FEATURES, terms)
        };
        let mut by_class: BTreeMap<&str, Vec<&Joined<'_>>> = BTreeMap::new();
        for j in joined {
            by_class.entry(j.class).or_default().push(j);
        }
        let classes: BTreeMap<&str, (Vec<f64>, usize)> = by_class
            .into_iter()
            .map(|(class, ops)| (class, (fit_of(&ops), ops.len())))
            .collect();
        Model {
            pooled: fit_of(&joined.iter().collect::<Vec<_>>()),
            estimates: joined
                .iter()
                .map(|j| predict(&classes[j.class].0, j.op))
                .collect(),
            classes,
        }
    }

    /// How well it fits, and its classes.
    fn text(&self, joined: &[Joined<'_>]) -> String {
        let n = joined.len() as f64;
        let mean = joined.iter().map(|j| j.span_us).sum::<f64>() / n;
        let rss: f64 = joined
            .iter()
            .zip(&self.estimates)
            .map(|(j, p)| (j.span_us - p) * (j.span_us - p))
            .sum();
        let tss: f64 = joined
            .iter()
            .map(|j| (j.span_us - mean) * (j.span_us - mean))
            .sum();
        let pooled_rss: f64 = joined
            .iter()
            .map(|j| (j.span_us - predict(&self.pooled, j.op)).powi(2))
            .sum();
        let mut text = format!(
            "# {} ops joined by sequence; {} classes: rms {:.2} us of a mean span {mean:.2} us, \
             R^2 {:.3} (pooled alone: R^2 {:.3})\n\
             # class <intercept_us> <entry_us> <unit_kb_us> <l1_kb_us> <mflop_us> <move_us> <slot_us> <copy_us> <name>\n",
            joined.len(),
            self.classes.len(),
            (rss / n).sqrt(),
            1.0 - rss / tss,
            1.0 - pooled_rss / tss,
        );
        text += &class_line("*", &self.pooled);
        for (class, (x, ops)) in &self.classes {
            text += &format!("# {ops} ops\n");
            text += &class_line(class, x);
        }
        text
    }
}

/// The classes no replay measured an op of: each a cost an op, from what each trace's median replay
/// took beyond its measured ops' spans and the fit's estimate of its other unmeasured ops
/// (non-negative least squares over the traces). As class lines, and a table of what each trace left.
fn beyond_the_fit(
    joins: &Joins<'_>,
    model: &Model<'_>,
    walls: &BTreeMap<String, f64>,
) -> Result<(String, String), String> {
    let Joins { joined, unmeasured } = joins;
    let mut unseen: Vec<&str> = unmeasured
        .values()
        .flatten()
        .map(|o| op_class(o["what"].str()))
        .filter(|c| !model.classes.contains_key(c))
        .collect();
    unseen.sort_unstable();
    unseen.dedup();
    if unseen.len() > MOST_COLUMNS {
        return Err(format!(
            "no replay measured an op of {} of the plan's classes, and a fit tells at most {MOST_COLUMNS} apart: the \
             plan must be of the profiled build ({})",
            unseen.len(),
            unseen.join(", ")
        ));
    }
    let (mut text, mut beyond) = (String::new(), String::new());
    if !unseen.is_empty() {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (t, ops) in unmeasured {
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
                let c = op_class(o["what"].str());
                match model.classes.get(c) {
                    Some((x, _)) => rest -= predict(x, o),
                    None => {
                        let at = unseen.binary_search(&c);
                        row[at.expect("a class of no fit is an unseen one")] += 1.0;
                    }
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
    Ok((text, beyond))
}

/// Each trace's sums (the card's, the fit's, the plan's own estimate), and the classes the fit misses most.
fn sums(joined: &[Joined<'_>], estimates: &[f64]) -> String {
    let mut report = String::new();
    // Each trace's joined ops: the card's sum, the fit's and the plan's own estimate.
    let mut by_trace: BTreeMap<&str, [f64; 3]> = BTreeMap::new();
    for (j, p) in joined.iter().zip(estimates) {
        let t = by_trace.entry(j.trace).or_default();
        t[0] += j.span_us;
        t[1] += p;
        t[2] += j.op["est_us"].num();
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
    for (j, p) in joined.iter().zip(estimates) {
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
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A profile of another build leaves most of the plan's classes unmeasured: that is said, with their names.
    #[test]
    fn a_profile_that_measured_too_little_is_refused() {
        let fit = |unmeasured: usize| {
            let measured = json!({"what": "add", "entries_busiest": 3});
            let others: Vec<Json> = (0..unmeasured)
                .map(|i| json!({"what": format!("other{i}")}))
                .collect();
            let joined = |span_us| Joined {
                trace: "Step",
                class: "add",
                op: &measured,
                span_us,
            };
            let joins = Joins {
                joined: vec![joined(10.0), joined(12.0)],
                unmeasured: BTreeMap::from([("Step", others.iter().collect())]),
            };
            let model = Model::of(&joins.joined, FEATURES);
            beyond_the_fit(&joins, &model, &BTreeMap::from([("Step".into(), 100.0)]))
        };
        let (costs, _) = fit(2).unwrap();
        assert!(
            costs.contains(" other0\n") && costs.contains(" other1\n"),
            "{costs}"
        );
        let e = fit(MOST_COLUMNS + 1).unwrap_err();
        assert!(
            e.contains("of 13 of the plan's classes") && e.contains("other12"),
            "{e}"
        );
    }
}
