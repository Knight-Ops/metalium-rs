//! `cargo xtask bench`: the silicon runner's benchmark preset and the collection of what it reports.

use std::time::Duration;

use super::{command, parse, run_opts, Finished, BENCH};
use crate::cli::{Args, Command};
use crate::json::Fields;
use crate::testrun::Verdict;
use crate::util::workspace_root;

pub const COMMAND: Command = command("bench", USAGE);

const USAGE: &str = "\
usage: cargo xtask bench [silicon options]

  Runs the firmware benchmarks (`BENCH` in xtask/src/silicon.rs, or the
  given --filter selection) as `cargo xtask silicon --release
  --include-ignored`, with a 900 s per-test limit unless --timeout-secs says
  otherwise, then collects every `BENCH {json}` line the tests printed into

    target/silicon/bench/<stamp>.jsonl   one record per line, with its test
    target/silicon/bench/<stamp>.md      the same as a table

  Takes every `cargo xtask silicon` option; see `cargo xtask silicon --help`.";

/// `cargo xtask bench`: the benchmark preset of the silicon runner, plus the
/// collection of what the benchmarks reported.
pub fn bench(args: &Args) -> Result<(), String> {
    let mut o = parse(args)?;
    if o.split {
        return Err(
            args.wrong("a benchmark's times are taken with the other card idle: no --split")
        );
    }
    o.release = true;
    o.include_ignored = true;
    if !o.timeout_given {
        o.timeout = Duration::from_secs(900);
    }
    if o.filters.is_empty() {
        o.filters
            .extend(BENCH.iter().map(std::string::ToString::to_string));
    }
    let Some((stamp, results)) = run_opts(&o)? else {
        return Ok(());
    };
    let dir = workspace_root().join("target/silicon/bench");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let (jsonl, md) = collect(&results);
    let jsonl_path = dir.join(format!("{stamp}.jsonl"));
    let md_path = dir.join(format!("{stamp}.md"));
    std::fs::write(&jsonl_path, jsonl).map_err(|e| format!("{}: {e}", jsonl_path.display()))?;
    std::fs::write(&md_path, md).map_err(|e| format!("{}: {e}", md_path.display()))?;
    println!(
        "benchmarks collected into {} and {}",
        jsonl_path.display(),
        md_path.display()
    );
    if results.iter().all(|r| r.verdict == Verdict::Pass) {
        Ok(())
    } else {
        Err("a benchmark failed; what the others reported was still collected".into())
    }
}

/// Every `BENCH` record the tests printed, a line each with its test, and the results among them as a table under the
/// first conditions reported.
fn collect(results: &[Finished]) -> (String, String) {
    let mut jsonl = String::new();
    let mut md = String::from(
        "| test | dev | result | timed | median | unit | p10 | p90 | GB/s | % of peak | peak |\n\
         |---|--:|---|---|--:|---|--:|--:|--:|--:|---|\n",
    );
    let mut conditions = String::new();
    for Finished {
        dev,
        test: full,
        verdict,
        out,
        ..
    } in results
    {
        let text = std::fs::read_to_string(out).unwrap_or_default();
        for rec in text.lines().filter_map(|l| l.strip_prefix("BENCH ")) {
            let fields = match Fields::parse(rec) {
                Ok(fields) => fields,
                Err(e) => {
                    eprintln!(
                        "{full} printed a BENCH record that is no JSON ({e}), left out: {rec}"
                    );
                    continue;
                }
            };
            jsonl += &format!("{{\"test\":\"{full}\",\"dev\":{dev},\"verdict\":\"{verdict}\",\"record\":{rec}}}\n");
            if fields.text("kind").as_deref() == Some("conditions") {
                if conditions.is_empty() {
                    conditions = rec.to_string();
                }
                continue;
            }
            let f = |k: &str| fields.text(k).unwrap_or_default();
            md += &format!(
                "| {} | {dev} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                full.split("::").last().unwrap_or(full),
                f("key"),
                f("timed"),
                num(&f("median")),
                f("unit"),
                num(&f("p10")),
                num(&f("p90")),
                f("gbps"),
                f("pct_of_peak"),
                f("peak"),
            );
        }
    }
    (jsonl, format!("conditions: `{conditions}`\n\n{md}"))
}

fn num(s: &str) -> String {
    s.parse::<f64>()
        .map_or(s.to_string(), |v| format!("{v:.3}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table repeats a record's figures as written, and a record cut short costs only itself.
    #[test]
    fn records_are_collected_with_their_test() {
        let dir = std::env::temp_dir().join(format!("xtask-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("out.txt");
        let conditions = r#"{"kind":"conditions","card":0,"sha":"abc"}"#;
        let result = r#"{"kind":"result","key":"read \"a\"","unit":"us","timed":"host","median":1.25,"p10":1,"p90":2,"n":7,"gbps":487.1200}"#;
        let printed =
            format!("MEASURE x\nBENCH {conditions}\nBENCH {result}\nBENCH {{\"kind\":\"resu\nok\n");
        std::fs::write(&out, printed).unwrap();
        let results = [Finished {
            dev: 1,
            test: "bin::path::test".to_string(),
            verdict: Verdict::Pass,
            secs: 1.0,
            out,
        }];
        let (jsonl, md) = collect(&results);
        std::fs::remove_dir_all(&dir).unwrap();
        let line = |record: &str| {
            format!(
                "{{\"test\":\"bin::path::test\",\"dev\":1,\"verdict\":\"PASS\",\"record\":{record}}}"
            )
        };
        assert_eq!(
            jsonl.lines().collect::<Vec<_>>(),
            [line(conditions), line(result)]
        );
        assert!(
            md.starts_with(&format!("conditions: `{conditions}`\n\n| test |")),
            "{md}"
        );
        let row = r#"| test | 1 | read "a" | host | 1.250 | us | 1.000 | 2.000 | 487.1200 |  |  |"#;
        assert_eq!(md.lines().last().unwrap(), row);
    }
}
