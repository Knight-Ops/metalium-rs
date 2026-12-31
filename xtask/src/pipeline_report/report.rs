//! The report of one profile: its classes, then one class's units.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::fit::{fit, median, spearman, Fit};
use super::read::{classes, Op};
use super::Model;

/// The report: a table of classes, then (with `units`) that class's units.
pub(super) fn report(ops: &[Op], names: &[String], units: Option<&str>, model: &Model) -> String {
    let mut out = String::new();
    if ops.is_empty() {
        out.push_str("no products in this source\n\n");
        return out;
    }
    let class = classes(ops, names);
    let mut by: BTreeMap<&str, Vec<(&Op, Fit)>> = BTreeMap::new();
    let mut order: Vec<&str> = Vec::new();
    for (op, c) in ops.iter().zip(&class) {
        if !by.contains_key(c.as_str()) {
            order.push(c);
        }
        let column = model.columns.get(c.as_str()).copied();
        by.entry(c)
            .or_default()
            .push((op, fit(op, model.peak_gbps, column)));
    }
    let _ = writeln!(
        out,
        "Medians over each class's ops (us; MB read in the op's own span). saving: slowest less \
         ideal (in whole columns where a column shows), summed over the class's ops, ms a step.\n\n\
         | class | ops | units | batches a unit | MB | slowest | mean | slowest / mean | even | \
         ideal | column MB | ideal, whole columns | saving ms | R² share | rank corr. position | \
         replay p10..p90 | residual p10..p90 | slowest most often |\n\
         |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|"
    );
    let mut total_saving = 0.0;
    for c in &order {
        let rows = &by[c];
        let saving = saving(rows);
        total_saving += saving;
        out += &class_row(c, rows, saving);
    }
    let _ = writeln!(out, "\nAll classes' saving: {total_saving:.3} ms a step.\n");
    if let Some(name) = units {
        match by.get(name) {
            Some(rows) => out += &class_units(name, rows),
            None => {
                let _ = writeln!(out, "no class `{name}` (classes: {})\n", order.join(", "));
            }
        }
    }
    out
}

/// A class's ops, each with its fit.
type Rows<'a> = [(&'a Op, Fit)];

/// What the ideal deal, in whole columns where a column shows, takes off the class's slowest units, ms a step.
fn saving(rows: &Rows<'_>) -> f64 {
    rows.iter()
        .map(|(_, x)| x.slowest - x.whole.unwrap_or(x.ideal))
        .sum::<f64>()
        / 1e3
}

/// A figure, or `-` where no op of the class has it.
fn figure(v: f64, digits: usize) -> String {
    if v.is_nan() {
        "-".to_string()
    } else {
        format!("{v:.digits$}")
    }
}

/// A class's line of the table.
fn class_row(c: &str, rows: &Rows<'_>, saving: f64) -> String {
    let m = |f: &dyn Fn(&Fit) -> f64| median(rows.iter().map(|(_, x)| f(x)).collect());
    let known =
        |f: &dyn Fn(&Fit) -> Option<f64>| median(rows.iter().filter_map(|(_, x)| f(x)).collect());
    format!(
        "| {c} | {} | {} | {} | {:.2} | {:.1} | {:.1} | {:.2} | {:.1} | {:.1} | {} | {} | {:.3} | {} | {} | {} | {} | {} |\n",
        rows.len(),
        median(rows.iter().map(|(op, _)| op.units.len() as f64).collect()),
        figure(batches(rows), 2),
        m(&|f| f.total_mb),
        m(&|f| f.slowest),
        m(&|f| f.mean),
        m(&|f| f.slowest / f.mean),
        m(&|f| f.even),
        m(&|f| f.ideal),
        figure(known(&|f| f.granule), 3),
        figure(known(&|f| f.whole), 1),
        saving,
        figure(known(&|f| f.r2), 2),
        figure(position(rows), 2),
        figure(chance(rows), 1),
        figure(between(rows), 1),
        slowest_often(rows),
    )
}

/// The rank correlation of the units' residuals from one op of the class to the next, over the units of the common
/// share in both.
fn position(rows: &Rows<'_>) -> f64 {
    median(
        rows.windows(2)
            .filter_map(|w| {
                let (p, q) = (&w[0].1, &w[1].1);
                let common: Vec<u16> = p
                    .modal
                    .iter()
                    .copied()
                    .filter(|u| q.modal.contains(u))
                    .collect();
                let x: Vec<f64> = common.iter().map(|u| p.residuals[u]).collect();
                let y: Vec<f64> = common.iter().map(|u| q.residuals[u]).collect();
                spearman(&x, &y)
            })
            .collect(),
    )
}

/// A modal unit's own spread over replays, to hold against [`between`].
fn chance(rows: &Rows<'_>) -> f64 {
    median(
        rows.iter()
            .flat_map(|(op, f)| {
                op.units
                    .iter()
                    .filter(|x| f.modal.contains(&x.unit))
                    .filter_map(|x| x.spread.map(|(lo, hi)| hi - lo))
            })
            .collect(),
    )
}

/// The spread of residuals between an op's modal units.
fn between(rows: &Rows<'_>) -> f64 {
    median(
        rows.iter()
            .map(|(_, f)| {
                let mut r: Vec<f64> = f.modal.iter().map(|u| f.residuals[u]).collect();
                r.sort_by(f64::total_cmp);
                let at = |q: f64| r[((r.len() - 1) as f64 * q).round() as usize];
                if r.is_empty() {
                    f64::NAN
                } else {
                    at(0.9) - at(0.1)
                }
            })
            .collect(),
    )
}

/// The batches of a unit.
fn batches(rows: &Rows<'_>) -> f64 {
    median(
        rows.iter()
            .filter_map(|(op, _)| {
                let b: Vec<f64> = op
                    .units
                    .iter()
                    .filter_map(|x| x.batches.map(f64::from))
                    .collect();
                (!b.is_empty()).then(|| b.iter().sum::<f64>() / b.len() as f64)
            })
            .collect(),
    )
}

/// The units that are an op's slowest most often, with how often.
fn slowest_often(rows: &Rows<'_>) -> String {
    let mut often: BTreeMap<u16, u32> = BTreeMap::new();
    for (_, f) in rows {
        *often.entry(f.slowest_unit).or_default() += 1;
    }
    let mut often: Vec<_> = often.into_iter().collect();
    often.sort_by_key(|&(u, n)| (std::cmp::Reverse(n), u));
    let often: Vec<String> = often
        .iter()
        .take(4)
        .map(|(u, n)| format!("{u} x{n}"))
        .collect();
    often.join(", ")
}

/// A class's units, each over all its ops.
fn class_units(name: &str, rows: &Rows<'_>) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Class `{name}`'s units, each a median over its {} ops:\n\n\
         | unit | MB | work us | residual us | replay p10..p90 us | batches | slowest in |\n\
         |--:|--:|--:|--:|--:|--:|--:|",
        rows.len()
    );
    /// One unit's lines over the class's ops.
    #[derive(Default)]
    struct Lines {
        mb: Vec<f64>,
        work: Vec<f64>,
        residual: Vec<f64>,
        spread: Vec<f64>,
        batches: Vec<f64>,
        slowest: u32,
    }
    let mut per: BTreeMap<u16, Lines> = BTreeMap::new();
    for (op, f) in rows {
        for x in &op.units {
            let e = per.entry(x.unit).or_default();
            e.mb.push(x.span_mb);
            e.work.push(x.work);
            e.residual.push(f.residuals[&x.unit]);
            if let Some((lo, hi)) = x.spread {
                e.spread.push(hi - lo);
            }
            if let Some(b) = x.batches {
                e.batches.push(f64::from(b));
            }
            if f.slowest_unit == x.unit {
                e.slowest += 1;
            }
        }
    }
    for (u, l) in per {
        let Lines {
            mb,
            work,
            residual: res,
            spread,
            batches,
            slowest,
        } = l;
        let _ = writeln!(
            out,
            "| {u} | {:.3} | {:.1} | {:+.1} | {} | {} | {slowest} |",
            median(mb),
            median(work),
            median(res),
            figure(median(spread), 1),
            figure(median(batches), 1),
        );
    }
    out.push('\n');
    out
}
