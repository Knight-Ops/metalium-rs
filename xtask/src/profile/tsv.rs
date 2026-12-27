//! The profile mode's tab-separated files, read by column name.
//!
//! Every reader of a profile goes through here (`cargo xtask profile`, `profile-diff`,
//! `pipeline-report`, `plan-fit`, `plan-score`), so what a missing column or a blank cell means is
//! decided once: a column the profile's version did not record is an error that names it
//! ([`Tsv::need`]), and a blank cell is no value ([`Tsv::num`]), never a zero.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A tab-separated file by column name.
pub(crate) struct Tsv {
    /// What messages call it: the file's name.
    name: String,
    /// The columns in the file's order.
    pub(crate) header: Vec<String>,
    cols: BTreeMap<String, usize>,
    pub(crate) rows: Vec<Vec<String>>,
}

impl Tsv {
    pub(crate) fn parse(name: &str, text: &str) -> Tsv {
        let mut lines = text.lines();
        let header: Vec<String> = lines
            .next()
            .unwrap_or("")
            .split('\t')
            .map(str::to_string)
            .collect();
        let cols = header
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), i))
            .collect();
        let rows = lines
            .map(|l| l.split('\t').map(str::to_string).collect())
            .collect();
        Tsv {
            name: name.to_string(),
            header,
            cols,
            rows,
        }
    }

    pub(crate) fn read(path: &Path) -> Result<Tsv, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        Ok(Tsv::parse(&name, &text))
    }

    pub(crate) fn has(&self, col: &str) -> bool {
        self.cols.contains_key(col)
    }

    /// An error naming the first of `cols` this file does not have.
    pub(crate) fn need(&self, cols: &[&str]) -> Result<(), String> {
        match cols.iter().find(|c| !self.has(c)) {
            None => Ok(()),
            Some(c) => Err(format!(
                "{} has no `{c}` column: a typo, or not recorded by the version that wrote this \
                 profile (`profile rows <run> {} --columns` lists its {})",
                self.name,
                self.name.trim_end_matches(".tsv"),
                self.header.len()
            )),
        }
    }

    pub(crate) fn text<'a>(&self, row: &'a [String], col: &str) -> &'a str {
        self.cols
            .get(col)
            .and_then(|&i| row.get(i))
            .map_or("", String::as_str)
    }

    /// The column's value: `None` where the cell is blank or this profile's version does not
    /// record it.
    pub(crate) fn num(&self, row: &[String], col: &str) -> Option<f64> {
        self.text(row, col).parse().ok()
    }
}

/// Every directory at most `depth` below `dir` (itself included) that holds a file `name`, sorted.
/// A directory that holds it is not searched further.
pub(crate) fn holding(dir: &Path, name: &str, depth: u32) -> Vec<PathBuf> {
    fn walk(dir: &Path, name: &str, depth: u32, out: &mut Vec<PathBuf>) {
        if dir.join(name).is_file() {
            out.push(dir.to_path_buf());
            return;
        }
        if depth == 0 {
            return;
        }
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            if e.path().is_dir() {
                walk(&e.path(), name, depth - 1, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, name, depth, &mut out);
    out.sort();
    out
}

/// Each trace's op count from a profile's summary (the line under `## Trace <name>`): what a
/// profile written before `replays.tsv` had `trace_ops` says only there.
pub(crate) fn summary_ops(text: &str) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut trace: Option<&str> = None;
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("## ") {
            trace = name.strip_prefix("Trace ");
        } else if let (Some(name), Some((n, _))) = (trace, line.split_once(" ops, ")) {
            if let Ok(n) = n.parse() {
                let nth = seen.entry(name).or_insert(0);
                *nth += 1;
                out.push((numbered(name, *nth), n));
                trace = None;
            }
        }
    }
    out
}

/// Names for the rows of several traces, some of one name (a model of one to four layers, each
/// with its chunk): the rows are written trace by trace, so a count that starts again is the next
/// one's, named `<name> #2` and on.
#[derive(Default)]
pub(crate) struct Names(BTreeMap<String, (usize, usize)>);

impl Names {
    pub(crate) fn of(&mut self, source: &str, count: usize) -> String {
        let (nth, last) = self.0.entry(source.to_string()).or_insert((1, 0));
        if count < *last {
            *nth += 1;
        }
        *last = count;
        numbered(source, *nth)
    }
}

fn numbered(source: &str, nth: usize) -> String {
    match nth {
        1 => source.to_string(),
        n => format!("{source} #{n}"),
    }
}

/// The middle of `v`, the later of two: the profile mode's own median. 0 of nothing.
pub(crate) fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_column_is_named_and_a_blank_cell_is_no_value() {
        let t = Tsv::parse("ops.tsv", "source\tspan_us\tbest_us\nStep\t2.5\t\nStep\t3");
        assert_eq!(t.num(&t.rows[0], "span_us"), Some(2.5));
        // Blank, and past the end of a short line.
        assert_eq!(t.num(&t.rows[0], "best_us"), None);
        assert_eq!(t.num(&t.rows[1], "best_us"), None);
        assert!(t.need(&["source", "best_us"]).is_ok());
        let e = t.need(&["span_us", "part_issue_us"]).unwrap_err();
        assert!(e.contains("ops.tsv has no `part_issue_us` column"), "{e}");
    }

    /// A profile that samples only a trace's first ops knows how many more there are.
    #[test]
    fn the_summary_says_how_many_ops_a_trace_has() {
        let text =
            "# p\n## Eager ops\n5 ops, 1\n## Trace Chunk { c: 256 }\n\n233 ops, 17 replays\n\
                    9 ops, x\n## Replays\n4 ops, y\n";
        assert_eq!(summary_ops(text), [("Chunk { c: 256 }".to_string(), 233)]);
    }
}
