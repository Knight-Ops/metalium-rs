//! `cargo xtask plan-diff`: two plans op by op.

use std::collections::BTreeMap;
use std::path::Path;

use super::traces;
use crate::cli::{Args, Command};
use crate::json::{Json, Reading};

pub const COMMAND: Command = Command {
    name: "plan-diff",
    takes: 2..=2,
    valued: &[],
    bare: &[],
    help: Some(USAGE),
};

const USAGE: &str = "\
usage: cargo xtask plan-diff <before-dir> <after-dir>

  Compares two plans (target/plan/<run>) op by op: each trace's ops joined by
  (index, label, what), the rows whose entries, programs or bytes changed, then
  each trace's totals before and after (ops, entries, programs, bytes, est_us,
  digest). Ops in only one plan are counted after each trace.";

/// What names an op of a trace in both plans.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct OpKey<'a> {
    index: u64,
    label: &'a str,
    what: &'a str,
}

/// A trace's ops by their names.
fn ops(trace: &Json) -> BTreeMap<OpKey<'_>, &Json> {
    let rows = trace["op_rows"].arr().iter();
    rows.map(|op| {
        let key = OpKey {
            index: op["index"].num() as u64,
            label: op["label"].str(),
            what: op["what"].str(),
        };
        (key, op)
    })
    .collect()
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
pub fn diff(args: &Args) -> Result<(), String> {
    let (a, b) = (
        traces(Path::new(&args.own[0]))?,
        traces(Path::new(&args.own[1]))?,
    );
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
        let (ops_a, ops_b) = (ops(ta), ops(tb));
        let mut rows = String::new();
        for (k, oa) in &ops_a {
            let Some(ob) = ops_b.get(k) else { continue };
            let changed: Vec<String> = OP_FIELDS
                .iter()
                .filter(|f| oa[*f].num() != ob[*f].num())
                .map(|f| format!("{f} {} -> {}", oa[*f].num(), ob[*f].num()))
                .collect();
            if !changed.is_empty() {
                rows += &format!(
                    "| {} | {} | {} | {} |\n",
                    k.index,
                    k.label,
                    k.what,
                    changed.join("; ")
                );
            }
        }
        if rows.is_empty() {
            out += "every op joined is unchanged\n";
        } else {
            out += &format!("| index | label | what | changed |\n|--:|---|---|---|\n{rows}");
        }
        let only_a: Vec<_> = ops_a
            .iter()
            .filter(|(k, _)| !ops_b.contains_key(k))
            .collect();
        let only_b: Vec<_> = ops_b
            .iter()
            .filter(|(k, _)| !ops_a.contains_key(k))
            .collect();
        if !only_a.is_empty() || !only_b.is_empty() {
            out += &format!(
                "\nops only before: {}; only after: {}\n",
                only_a.len(),
                only_b.len()
            );
            for (side, only) in [("before", &only_a), ("after", &only_b)] {
                for (k, o) in only.iter().take(12) {
                    out += &format!(
                        "- {side}: {} {} `{}`: entries {}, programs {}\n",
                        k.index,
                        k.label,
                        k.what,
                        o["entries"].num(),
                        o["programs"].num()
                    );
                }
            }
        }
        out += "\n| total | before | after | change |\n|---|--:|--:|--:|\n";
        for f in TRACE_FIELDS {
            let (x, y) = (ta[f].num(), tb[f].num());
            let pct = if x != 0.0 {
                format!("{:+.2}%", (y - x) / x * 100.0)
            } else {
                "-".into()
            };
            out += &format!("| {f} | {x} | {y} | {pct} |\n");
        }
        out += &format!(
            "| digest | {} | {} | {} |\n\n",
            ta["digest"].str(),
            tb["digest"].str(),
            if ta["digest"] == tb["digest"] {
                "same"
            } else {
                "differs"
            }
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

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
