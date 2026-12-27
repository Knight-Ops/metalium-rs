//! What `cargo xtask profile`'s commands print.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use super::load::{runs, trace_of_rows, Profile, Trace};
use super::tsv::{median, Tsv};

/// An answer: how much of the trace it rests on, then the answer itself. Kept apart so that
/// `--tsv` can leave nothing but rows on stdout.
#[derive(Debug)]
pub(super) struct Answer {
    pub(super) head: String,
    pub(super) body: String,
}

/// How many rows to print, and how.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    /// `None` for all of them.
    pub(super) rows: Option<usize>,
    pub(super) tsv: bool,
}

/// The longest label printed in a table; `profile op` and `--tsv` print it whole.
const LABEL: usize = 110;

fn cut(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}...", &s[..i]),
        None => s.to_string(),
    }
}

/// `rows` under `head`: aligned with the last column to the left, or tab-separated.
fn table(head: &[String], rows: &[Vec<String>], shape: Shape, what: &str) -> String {
    let shown = &rows[..shape.rows.unwrap_or(rows.len()).min(rows.len())];
    let mut out = String::new();
    if shape.tsv {
        for r in std::iter::once(head).chain(shown.iter().map(Vec::as_slice)) {
            let _ = writeln!(out, "{}", r.join("\t"));
        }
    } else {
        let all = || std::iter::once(head).chain(shown.iter().map(Vec::as_slice));
        let width = |c: usize| {
            all()
                .map(|r| cut(&r[c], LABEL).chars().count())
                .max()
                .unwrap_or(0)
        };
        let widths: Vec<usize> = (0..head.len()).map(width).collect();
        for r in all() {
            let (last, first) = r.split_last().expect("a column");
            for (c, w) in first.iter().zip(&widths) {
                let _ = write!(out, "{:>w$}  ", cut(c, LABEL));
            }
            let _ = writeln!(out, "{}", cut(last, LABEL));
        }
        if shown.len() < rows.len() {
            let _ = writeln!(
                out,
                "... {} more {what} not shown (-n <count> or --all)",
                rows.len() - shown.len()
            );
        }
    }
    out
}

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn share(part: f64, of: f64) -> String {
    if of > 0.0 {
        format!("{:.1}%", 100.0 * part / of)
    } else {
        "-".into()
    }
}

/// A number as short as it can be read: whole where it is whole.
fn number(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.0}")
    } else {
        format!("{v:.3}")
    }
}

/// `ops.tsv`'s columns that split an op's span: `(column, name)`.
fn part_columns(ops: &Tsv) -> Vec<(String, String)> {
    let name = |c: &str| Some(c.strip_prefix("part_")?.strip_suffix("_us")?.to_string());
    ops.header
        .iter()
        .filter_map(|c| Some((c.clone(), name(c)?)))
        .collect()
}

/// The parts of `rows`' spans, largest first, us.
fn parts(ops: &Tsv, rows: &[usize]) -> Vec<(String, f64)> {
    let sum = |c: &str| {
        rows.iter()
            .filter_map(|&n| ops.num(&ops.rows[n], c))
            .sum::<f64>()
    };
    let mut v: Vec<(String, f64)> = part_columns(ops)
        .into_iter()
        .map(|(c, name)| (name, sum(&c)))
        .filter(|(_, us)| *us > 0.0)
        .collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

/// The two largest parts in brief: `issue 43%, land 23%`.
fn mostly(ops: &Tsv, rows: &[usize], span: f64) -> String {
    let v: Vec<String> = parts(ops, rows)
        .into_iter()
        .take(2)
        .map(|(name, us)| format!("{name} {:.0}%", 100.0 * us / span.max(1e-9)))
        .collect();
    if v.is_empty() {
        "not split".into()
    } else {
        v.join(", ")
    }
}

// ---------------------------------------------------------------- ls

/// Unix seconds as a UTC date and time.
fn date(secs: u64) -> String {
    // Days since 0000-03-01, in the 400-year cycle's terms (civil-from-days).
    let z = secs / 86_400 + 719_468;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (
        doy - (153 * mp + 2) / 5 + 1,
        if mp < 10 { mp + 3 } else { mp - 9 },
    );
    let y = yoe + z / 146_097 * 400 + u64::from(m <= 2);
    let s = secs % 86_400;
    format!("{y}-{m:02}-{d:02} {:02}:{:02} UTC", s / 3600, s / 60 % 60)
}

pub(super) fn ls(root: &Path, shape: Shape) -> Result<Answer, String> {
    let runs = runs(root);
    if runs.is_empty() {
        return Err(format!(
            "no profile under {}: `cargo xtask bench|silicon --profile` writes one, and the other \
             commands also take a path",
            root.display()
        ));
    }
    let shown = shape.rows.unwrap_or(runs.len()).min(runs.len());
    let mut out = String::new();
    if shape.tsv {
        out += "run\tprofile\ttrace\ttimed\tops\tspans_us\twall_us\n";
    }
    for run in &runs[..shown] {
        if !shape.tsv {
            let when = run
                .id
                .parse()
                .map_or(String::new(), |s| format!("  {}", date(s)));
            let _ = writeln!(out, "{}{when}", run.id);
            if run.chips.is_empty() {
                out += "  no ops.tsv: the run wrote no profile\n";
            }
        }
        for chip in &run.chips {
            let below = chip
                .strip_prefix(&run.dir)
                .unwrap_or(chip)
                .display()
                .to_string();
            // One unreadable profile does not hide the others.
            let p = match Profile::load(chip) {
                Ok(p) => p,
                Err(e) => {
                    if !shape.tsv {
                        let _ = writeln!(out, "  {below}: {e}");
                    }
                    continue;
                }
            };
            if !shape.tsv {
                let _ = writeln!(out, "  {below}");
            }
            for t in &p.traces {
                if shape.tsv {
                    let opt = |v: Option<String>| v.unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "{}\t{below}\t{}\t{}\t{}\t{:.3}\t{}",
                        run.id,
                        t.name,
                        t.rows.len(),
                        opt(t.ops.map(|n| n.to_string())),
                        t.spans_us,
                        opt(t.wall_us().map(|w| format!("{w:.3}")))
                    );
                } else {
                    let flag = if t.partial() { "  (partial)" } else { "" };
                    let _ = writeln!(
                        out,
                        "    {}{flag}",
                        t.coverage().lines().next().unwrap_or("")
                    );
                }
            }
        }
    }
    if shown < runs.len() && !shape.tsv {
        let _ = writeln!(
            out,
            "... {} older runs not shown (-n <count> or --all)",
            runs.len() - shown
        );
    }
    Ok(Answer {
        head: String::new(),
        body: out,
    })
}

// ---------------------------------------------------------------- show

/// How many labels `show` names a trace.
const LABELS: usize = 5;

pub(super) fn show(
    root: &Path,
    p: &Profile,
    want: Option<&str>,
    shape: Shape,
) -> Result<Answer, String> {
    let traces: Vec<&Trace> = match want {
        Some(_) => vec![p.trace(want)?],
        None => p.traces.iter().collect(),
    };
    let columns = part_columns(&p.ops);
    if shape.tsv {
        let mut head = strings(&[
            "trace", "ops", "timed", "whole", "spans_us", "wall_us", "lead_us",
        ]);
        head.extend(columns.iter().map(|(c, _)| c.clone()));
        let rows: Vec<Vec<String>> = traces
            .iter()
            .map(|t| {
                let us = |v: Option<f64>| v.map_or(String::new(), |v| format!("{v:.3}"));
                let mut r = vec![
                    t.name.clone(),
                    t.ops.map_or(String::new(), |n| n.to_string()),
                    t.rows.len().to_string(),
                    t.whole.to_string(),
                    us(Some(t.spans_us)),
                    us(t.wall_us()),
                    us((!t.leads.is_empty()).then(|| median(t.leads.clone()))),
                ];
                let by: BTreeMap<String, f64> = parts(&p.ops, &t.rows).into_iter().collect();
                r.extend(
                    columns
                        .iter()
                        .map(|(_, n)| us(Some(by.get(n).copied().unwrap_or(0.0)))),
                );
                r
            })
            .collect();
        return Ok(Answer {
            head: traces.iter().map(|t| t.coverage()).collect(),
            body: table(
                &head,
                &rows,
                Shape {
                    rows: None,
                    tsv: true,
                },
                "traces",
            ),
        });
    }
    let mut out = String::new();
    for t in &traces {
        out.push('\n');
        out += &t.coverage();
        if !t.walls.is_empty() {
            let _ = writeln!(
                out,
                "  replays: {} timed; the median waits {:.2} ms before it starts (programs put back, lists queued)",
                t.walls.len(),
                median(t.leads.clone()) / 1e3
            );
        }
        if t.rows.is_empty() {
            continue;
        }
        let split = parts(&p.ops, &t.rows);
        if columns.is_empty() {
            out += "  where the time went: not recorded in this profile (ops.tsv has no part_*_us columns)\n";
        } else if !split.is_empty() {
            let v: Vec<String> = split
                .iter()
                .filter(|(_, us)| *us >= 0.005 * t.spans_us)
                .map(|(n, us)| format!("{n} {}", share(*us, t.spans_us)))
                .collect();
            let _ = writeln!(out, "  where the time went: {}", v.join(", "));
        }
        if t.whole > 0 {
            let us: f64 = t
                .rows
                .iter()
                .map(|&n| &p.ops.rows[n])
                .filter(|r| p.ops.text(r, "timed") == "whole")
                .filter_map(|r| p.ops.num(r, "span_us"))
                .sum();
            let _ = writeln!(
                out,
                "  timed whole, so not split: {} ops, {}",
                t.whole,
                share(us, t.spans_us)
            );
        }
        let groups = by_label(&p.ops, &t.rows);
        for (label, rows, us) in groups.iter().take(LABELS) {
            let _ = writeln!(
                out,
                "  {:>9.2} ms {:>6}  {:>4} ops  {}",
                us / 1e3,
                share(*us, t.spans_us),
                rows.len(),
                cut(label, LABEL)
            );
        }
        if groups.len() > LABELS {
            let _ = writeln!(
                out,
                "  ... {} more labels: profile top --trace '{}'",
                groups.len() - LABELS,
                t.name
            );
        }
    }
    Ok(Answer {
        head: format!("{}\n", p.dir.strip_prefix(root).unwrap_or(&p.dir).display()),
        body: out,
    })
}

/// Ops taken together: their name, their rows in `ops.tsv` and their time, us.
type Group = (String, Vec<usize>, f64);

/// Each label's ops and time, the costliest first.
fn by_label(ops: &Tsv, rows: &[usize]) -> Vec<Group> {
    group(ops, rows, |n| ops.text(&ops.rows[n], "label").to_string())
}

fn group(ops: &Tsv, rows: &[usize], key: impl Fn(usize) -> String) -> Vec<Group> {
    let mut by: BTreeMap<String, (Vec<usize>, f64)> = BTreeMap::new();
    for &n in rows {
        let e = by.entry(key(n)).or_default();
        e.0.push(n);
        e.1 += ops.num(&ops.rows[n], "span_us").unwrap_or(0.0);
    }
    let mut v: Vec<_> = by.into_iter().map(|(k, (r, us))| (k, r, us)).collect();
    v.sort_by(|a, b| b.2.total_cmp(&a.2));
    v
}

// ---------------------------------------------------------------- top

#[derive(Clone, Copy, PartialEq)]
pub(super) enum By {
    Label,
    Op,
    Section,
}

/// The column `top` works out itself: an op's time over the best possible for its bytes, reads and
/// products.
const LOST: &str = "lost_us";

/// Whether a column's values add up over ops to something. A share, a rate or one unit's count does
/// not.
fn adds_up(col: &str) -> bool {
    const WHOLE: [&str; 13] = [
        "reads",
        "writes",
        "entries",
        "launches",
        "batches",
        "tile_products",
        "flops",
        "flop_phases",
        "push_words",
        "dropped_stamps",
        "copied_words",
        "plain_reads",
        "copies",
    ];
    let one_place =
        col.starts_with("hottest_") || col.starts_with("mean_") || col.starts_with("work_p");
    !one_place
        && (WHOLE.contains(&col)
            || col.starts_with("reads_to_")
            || ["_us", "_bytes", "_reads", "_writes", "_mb", "_moves"]
                .iter()
                .any(|s| col.ends_with(s)))
}

fn value(ops: &Tsv, row: &[String], col: &str) -> Option<f64> {
    if col == LOST {
        Some(ops.num(row, "span_us")? - ops.num(row, "best_us")?)
    } else {
        ops.num(row, col)
    }
}

pub(super) fn top(
    p: &Profile,
    want: Option<&str>,
    by: By,
    sort: &str,
    shape: Shape,
) -> Result<Answer, String> {
    let t = p.trace(want)?;
    let ops = &p.ops;
    ops.need(&[if sort == LOST { "best_us" } else { sort }])?;
    if by != By::Op && sort != LOST && !adds_up(sort) {
        return Err(format!(
            "`{sort}` does not add up over several ops: use --by op"
        ));
    }
    let groups = match by {
        By::Label => by_label(ops, &t.rows),
        By::Op => group(ops, &t.rows, |n| {
            ops.text(&ops.rows[n], "index").to_string()
        }),
        By::Section => {
            let of = sections(p, t)?;
            let index = |n: usize| ops.text(&ops.rows[n], "index").to_string();
            group(ops, &t.rows, |n| {
                of.get(&index(n))
                    .cloned()
                    .unwrap_or_else(|| "(no section)".into())
            })
        }
    };
    let mut blank = 0;
    let mut ranked: Vec<(Option<f64>, Group)> = groups
        .into_iter()
        .map(|g| {
            let v: Vec<f64> =
                g.1.iter()
                    .filter_map(|&n| value(ops, &ops.rows[n], sort))
                    .collect();
            blank += g.1.len() - v.len();
            ((!v.is_empty()).then(|| v.iter().sum()), g)
        })
        .collect();
    if ranked.iter().all(|(v, _)| v.is_none()) {
        return Err(format!("no op of {} has a number in `{sort}`", t.name));
    }
    // Stable, so equals stay by time; no value comes last.
    ranked.sort_by(|a, b| b.0.unwrap_or(f64::MIN).total_cmp(&a.0.unwrap_or(f64::MIN)));
    let extra = sort != "span_us";
    let mut head = match by {
        By::Op => strings(&["op", "us", "share", "units"]),
        _ => strings(&["ops", "us", "share", "us_each", "longest_op"]),
    };
    if extra {
        head.push(sort.into());
    }
    head.push("mostly".into());
    head.push(
        if by == By::Section {
            "section"
        } else {
            "label"
        }
        .into(),
    );
    let rows: Vec<Vec<String>> = ranked
        .iter()
        .map(|(v, (key, rows, us))| {
            let mut r = if by == By::Op {
                let units = ops.text(&ops.rows[rows[0]], "units");
                vec![
                    key.clone(),
                    format!("{us:.1}"),
                    share(*us, t.spans_us),
                    units.into(),
                ]
            } else {
                let span = |n: usize| ops.num(&ops.rows[n], "span_us").unwrap_or(0.0);
                let longest = rows
                    .iter()
                    .copied()
                    .max_by(|&a, &b| span(a).total_cmp(&span(b)));
                vec![
                    rows.len().to_string(),
                    format!("{us:.1}"),
                    share(*us, t.spans_us),
                    format!("{:.1}", us / rows.len() as f64),
                    longest
                        .map_or("", |n| ops.text(&ops.rows[n], "index"))
                        .into(),
                ]
            };
            if extra {
                r.push(v.map_or("-".into(), number));
            }
            r.push(mostly(ops, rows, *us));
            r.push(match by {
                By::Op => ops.text(&ops.rows[rows[0]], "label").into(),
                _ => key.clone(),
            });
            r
        })
        .collect();
    let mut body = table(
        &head,
        &rows,
        shape,
        if by == By::Op { "ops" } else { "groups" },
    );
    if blank > 0 && !shape.tsv {
        let _ = writeln!(
            body,
            "{blank} ops have no value in `{sort}`: left out of it, not counted as 0"
        );
    }
    Ok(Answer {
        head: t.coverage(),
        body,
    })
}

/// Each op's section by index (`waits.tsv` has them, where the run named its sections).
fn sections(p: &Profile, t: &Trace) -> Result<BTreeMap<String, String>, String> {
    let w = p.file("waits.tsv")?;
    w.need(&["source", "index", "section"])?;
    let of: BTreeMap<String, String> = trace_of_rows(&w)
        .into_iter()
        .zip(&w.rows)
        .filter(|(name, r)| *name == t.name && !w.text(r, "section").is_empty())
        .map(|(_, r)| {
            (
                w.text(r, "index").to_string(),
                w.text(r, "section").to_string(),
            )
        })
        .collect();
    if of.is_empty() {
        return Err(format!(
            "no op of {} is in a named section: profile with TT_SECTIONS=1",
            t.name
        ));
    }
    Ok(of)
}

// ---------------------------------------------------------------- op

/// The rows of `file` for one op, or why there are none.
fn op_rows(p: &Profile, file: &str, trace: &str, index: &str) -> Result<(Tsv, Vec<usize>), String> {
    if !p.dir.join(file).is_file() {
        return Err(format!("not recorded (no {file})"));
    }
    let t = p.file(file)?;
    let rows: Vec<usize> = trace_of_rows(&t)
        .iter()
        .enumerate()
        .filter(|(n, name)| *name == trace && t.text(&t.rows[*n], "index") == index)
        .map(|(n, _)| n)
        .collect();
    if rows.is_empty() {
        return Err(format!("no line for this op in {file}"));
    }
    Ok((t, rows))
}

/// The op `want` names: an index, a label, or a part of one label.
fn pick(p: &Profile, t: &Trace, want: &str) -> Result<(usize, String), String> {
    let ops = &p.ops;
    let text = |n: usize, c: &str| ops.text(&ops.rows[n], c);
    if want.parse::<u64>().is_ok() {
        return match t.rows.iter().find(|&&n| text(n, "index") == want) {
            Some(&n) => Ok((n, String::new())),
            None if t
                .ops
                .is_some_and(|ops| want.parse::<usize>().is_ok_and(|w| w < ops)) =>
            {
                Err(format!(
                    "{} has an op {want}, but no replay of this profile timed it",
                    t.name
                ))
            }
            None => Err(format!("no op {want} in this profile of {}", t.name)),
        };
    }
    let mut groups = by_label(ops, &t.rows);
    if groups.iter().any(|g| g.0 == want) {
        groups.retain(|g| g.0 == want);
    } else {
        groups.retain(|g| g.0.contains(want));
    }
    match &groups[..] {
        [] => Err(format!(
            "no label of {} contains `{want}`: see `profile top`",
            t.name
        )),
        [(label, rows, _)] => {
            let span = |n: usize| ops.num(&ops.rows[n], "span_us").unwrap_or(0.0);
            let mut rows = rows.clone();
            rows.sort_by(|&a, &b| span(b).total_cmp(&span(a)));
            let note = if rows.len() == 1 {
                String::new()
            } else {
                let list: Vec<String> = rows
                    .iter()
                    .take(12)
                    .map(|&n| format!("{} ({:.0} us)", text(n, "index"), span(n)))
                    .collect();
                let more = if rows.len() > 12 { ", ..." } else { "" };
                format!(
                    "{} ops have the label `{}`; this is the longest: {}{more}\n",
                    rows.len(),
                    cut(label, LABEL),
                    list.join(", ")
                )
            };
            Ok((rows[0], note))
        }
        many => {
            let list: Vec<String> = many
                .iter()
                .take(12)
                .map(|(l, r, us)| {
                    format!(
                        "  op {} of {}, {us:.0} us: {}",
                        text(r[0], "index"),
                        r.len(),
                        cut(l, LABEL)
                    )
                })
                .collect();
            Err(format!(
                "`{want}` is in {} labels; name one, or an op by its index:\n{}",
                many.len(),
                list.join("\n")
            ))
        }
    }
}

pub(super) fn op(
    p: &Profile,
    want: Option<&str>,
    which: &str,
    tsv: bool,
) -> Result<Answer, String> {
    let t = p.trace(want)?;
    let (n, note) = pick(p, t, which)?;
    let ops = &p.ops;
    let row = &ops.rows[n];
    let index = ops.text(row, "index");
    let num = |c: &str| ops.num(row, c);
    let mb = |c: &str| num(c).map(|v| v / 1e6);
    let mut out: Vec<(&str, String)> = Vec::new();
    let span = num("span_us").unwrap_or(0.0);
    out.push(("op", format!("{index} {}", ops.text(row, "label"))));
    out.push(("kernels", ops.text(row, "what").into()));
    out.push((
        "time",
        format!(
            "{span:.1} us, {} of the timed ops, on {} units (replays that timed it: {})",
            share(span, t.spans_us),
            ops.text(row, "units"),
            ops.text(row, "samples")
        ),
    ));
    let split = parts(ops, &[n]);
    out.push((
        "parts",
        if ops.text(row, "timed") == "whole" {
            "timed whole, by its barriers: what it spent the time on was not seen".into()
        } else if split.is_empty() {
            "not recorded (ops.tsv has no part_*_us columns)".into()
        } else {
            let v = split.iter().filter(|(_, us)| *us >= 0.005 * span);
            v.map(|(name, us)| format!("{name} {us:.1} us ({})", share(*us, span)))
                .collect::<Vec<_>>()
                .join(", ")
        },
    ));
    out.push((
        "best",
        match num("best_us") {
            Some(best) => format!(
                "{best:.1} us possible, held by {}; {:.1} us lost",
                ops.text(row, "best_limit"),
                span - best
            ),
            None => "not recorded".into(),
        },
    ));
    let mut traffic = format!(
        "{:.2} MB read in {} reads, {:.2} MB written",
        mb("read_bytes").unwrap_or(0.0),
        ops.text(row, "reads"),
        mb("write_bytes").unwrap_or(0.0)
    );
    if let Some(d) = num("distinct_read_bytes").filter(|d| *d > 0.0) {
        // Only reads whose place is known are counted in the distinct bytes.
        let placed = num("read_bytes").unwrap_or(0.0)
            - num("program_bytes").unwrap_or(0.0)
            - num("hidden_read_bytes").unwrap_or(0.0);
        let _ = write!(
            traffic,
            "; {:.2} MB of it different, read {:.1} times over",
            d / 1e6,
            placed / d
        );
    }
    out.push(("traffic", traffic));
    let sizes: Vec<String> = ops
        .header
        .iter()
        .filter_map(|c| Some((c.strip_prefix("reads_to_")?, num(c)?)))
        .filter(|(_, v)| *v > 0.0)
        .map(|(size, v)| format!("{} to {size} B", number(v)))
        .collect();
    if !sizes.is_empty() {
        out.push(("read sizes", sizes.join(", ")));
    }
    if let Some(idle) = num("idle_pct") {
        let pct = |c: &str| num(c).unwrap_or(0.0);
        out.push((
            "idle units",
            format!(
                "{idle:.0}% of the units' time: {:.0}% given nothing, {:.0}% done before the slowest, {:.0}% waiting for the other card{}",
                pct("unused_pct"),
                pct("uneven_pct"),
                pct("other_card_pct"),
                match ops.text(row, "slowest_had") {
                    "" => String::new(),
                    "neither" => "; the slowest had neither more entries nor more bytes".into(),
                    had => format!("; the slowest had {had}"),
                }
            ),
        ));
    }
    out.push((
        "units",
        op_rows(p, "skew.tsv", &t.name, index)
            .and_then(units)
            .unwrap_or_else(|e| e),
    ));
    out.push((
        "channels",
        op_rows(p, "channels.tsv", &t.name, index)
            .and_then(channels)
            .unwrap_or_else(|e| e),
    ));
    out.push((
        "mover",
        op_rows(p, "waits.tsv", &t.name, index)
            .and_then(mover)
            .unwrap_or_else(|e| e),
    ));
    let body = if tsv {
        out.iter().fold("field\tvalue\n".to_string(), |s, (k, v)| {
            s + k + "\t" + v + "\n"
        })
    } else {
        out.iter()
            .fold(String::new(), |s, (k, v)| s + &format!("{k:<10}  {v}\n"))
    };
    Ok(Answer {
        head: t.coverage() + &note,
        body,
    })
}

/// How the op's units compare: `skew.tsv`.
fn units((t, rows): (Tsv, Vec<usize>)) -> Result<String, String> {
    t.need(&["unit", "work_us"])?;
    let mut v: Vec<(f64, &str)> = rows
        .iter()
        .filter_map(|&n| Some((t.num(&t.rows[n], "work_us")?, t.text(&t.rows[n], "unit"))))
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (Some(least), Some(most)) = (v.first(), v.last()) else {
        return Err("no unit's work is recorded".into());
    };
    Ok(format!(
        "the slowest (unit {}) worked {:.1} us, the middle one {:.1}, the fastest (unit {}) {:.1}",
        most.1,
        most.0,
        v[v.len() / 2].0,
        least.1,
        least.0
    ))
}

/// Which memory channel served the most: `channels.tsv`.
fn channels((t, rows): (Tsv, Vec<usize>)) -> Result<String, String> {
    t.need(&["channel", "span_mb", "ahead_mb"])?;
    let mut by: BTreeMap<&str, f64> = BTreeMap::new();
    for &n in &rows {
        let r = &t.rows[n];
        let mb = t.num(r, "span_mb").unwrap_or(0.0) + t.num(r, "ahead_mb").unwrap_or(0.0);
        *by.entry(t.text(r, "channel")).or_default() += mb;
    }
    let total: f64 = by.values().sum();
    match by.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
        Some((c, mb)) if total > 0.0 => Ok(format!(
            "the busiest ({c}) served {mb:.2} of {total:.2} MB, {} (an eighth is even)",
            share(*mb, total)
        )),
        _ => Ok("no reads from memory at a known place".into()),
    }
}

/// What the slowest unit's data mover did: `waits.tsv`.
fn mover((t, rows): (Tsv, Vec<usize>)) -> Result<String, String> {
    t.need(&["unit", "busy_us", "hidden_us", "mean_busy_us"])?;
    let r = &t.rows[rows[0]];
    let num = |c: &str| t.num(r, c).unwrap_or(0.0);
    let busy = num("busy_us");
    let mut v: Vec<(&str, f64)> = t
        .header
        .iter()
        .filter(|c| {
            !c.starts_with("mean_") && !["busy_us", "span_us", "hidden_us"].contains(&c.as_str())
        })
        .filter_map(|c| Some((c.strip_suffix("_us")?, num(c))))
        .filter(|(_, us)| *us > 0.0)
        .collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    let v: Vec<String> = v
        .iter()
        .take(5)
        .map(|(n, us)| format!("{n} {us:.1}"))
        .collect();
    Ok(format!(
        "busy {busy:.1} us on unit {} (mean {:.1}), {:.1} of it hidden behind the barrier before; mostly {}",
        t.text(r, "unit"),
        num("mean_busy_us"),
        num("hidden_us"),
        v.join(", ")
    ))
}

// ---------------------------------------------------------------- rows

/// One `--where`: a column, a comparison and what it is compared with.
#[derive(Debug, PartialEq)]
pub(super) struct Filter {
    col: String,
    cmp: &'static str,
    with: String,
}

impl Filter {
    pub(super) fn parse(s: &str) -> Result<Filter, String> {
        let bad = || {
            format!(
                "--where '{s}': write <column><comparison><value>, with one of = != ~ !~ > >= < <="
            )
        };
        let at = s.find(['=', '!', '~', '>', '<']).ok_or_else(bad)?;
        let cmp = ["!=", "!~", ">=", "<=", "=", "~", ">", "<"]
            .into_iter()
            .find(|c| s[at..].starts_with(c))
            .ok_or_else(bad)?;
        let f = Filter {
            col: s[..at].trim().into(),
            cmp,
            with: s[at + cmp.len()..].trim().into(),
        };
        if f.col.is_empty() {
            return Err(bad());
        }
        if [">", ">=", "<", "<="].contains(&cmp) && f.with.parse::<f64>().is_err() {
            return Err(format!("--where '{s}': `{}` is not a number", f.with));
        }
        Ok(f)
    }

    /// A blank cell is no number, so it is never greater, less or equal to one.
    fn keeps(&self, t: &Tsv, row: &[String]) -> bool {
        let text = t.text(row, &self.col);
        let both = t.num(row, &self.col).zip(self.with.parse::<f64>().ok());
        let same = both.map_or(text == self.with, |(a, b)| a == b);
        match self.cmp {
            "=" => same,
            "!=" => !same,
            "~" => text.contains(&self.with),
            "!~" => !text.contains(&self.with),
            cmp => both.is_some_and(|(a, b)| match cmp {
                ">" => a > b,
                ">=" => a >= b,
                "<" => a < b,
                _ => a <= b,
            }),
        }
    }
}

/// What `rows` is asked for.
#[derive(Default)]
pub(super) struct Query {
    pub(super) trace: Option<String>,
    pub(super) filters: Vec<Filter>,
    pub(super) cols: Vec<String>,
    pub(super) sort: Option<String>,
    pub(super) ascending: bool,
}

/// `file` as the profile's own: `ops`, `ops.tsv`; or an error that lists what there is.
fn open(p: &Profile, file: &str) -> Result<Tsv, String> {
    let name = format!("{}.tsv", file.trim_end_matches(".tsv"));
    if !file.contains('/') && p.dir.join(&name).is_file() {
        return p.file(&name);
    }
    let mut have: Vec<String> = std::fs::read_dir(&p.dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            Some(
                e.file_name()
                    .to_string_lossy()
                    .strip_suffix(".tsv")?
                    .to_string(),
            )
        })
        .collect();
    have.sort();
    Err(format!(
        "no `{file}` in this profile; it has: {}",
        have.join(", ")
    ))
}

pub(super) fn columns(p: &Profile, file: &str) -> Result<Answer, String> {
    let t = open(p, file)?;
    let mut body = String::new();
    for c in &t.header {
        let example = t.rows.iter().map(|r| t.text(r, c)).find(|v| !v.is_empty());
        let _ = writeln!(
            body,
            "{c}\t{}",
            cut(example.unwrap_or("(always blank)"), 60)
        );
    }
    Ok(Answer {
        head: format!(
            "{} rows, {} columns, each with its first value:\n",
            t.rows.len(),
            t.header.len()
        ),
        body,
    })
}

pub(super) fn rows(p: &Profile, file: &str, q: &Query, shape: Shape) -> Result<Answer, String> {
    let t = open(p, file)?;
    let named: Vec<&str> = q
        .filters
        .iter()
        .map(|f| f.col.as_str())
        .chain(q.cols.iter().map(String::as_str))
        .chain(q.sort.as_deref())
        .collect();
    t.need(&named)?;
    let (trace, head) = match &q.trace {
        Some(want) => {
            let trace = p.trace(Some(want))?;
            (Some(trace.name.as_str()), trace.coverage())
        }
        None => (None, format!("{}\n", p.list())),
    };
    let of = trace_of_rows(&t);
    let mut kept: Vec<&Vec<String>> = t
        .rows
        .iter()
        .zip(&of)
        .filter(|(r, name)| {
            trace.is_none_or(|t| t == *name) && q.filters.iter().all(|f| f.keeps(&t, r))
        })
        .map(|(r, _)| r)
        .collect();
    if let Some(sort) = &q.sort {
        let numbers = kept.iter().any(|r| t.num(r, sort).is_some());
        kept.sort_by(|a, b| {
            let order = if numbers {
                // Blank cells last, either way round.
                match (t.num(a, sort), t.num(b, sort)) {
                    (Some(x), Some(y)) => x.total_cmp(&y),
                    (x, y) => return y.is_some().cmp(&x.is_some()),
                }
            } else {
                t.text(a, sort).cmp(t.text(b, sort))
            };
            if q.ascending {
                order
            } else {
                order.reverse()
            }
        });
    }
    // Without --cols: what tells rows apart, and what was asked about; all of a narrow file.
    let mut cols = q.cols.clone();
    if cols.is_empty() {
        const TELLS: [&str; 10] = [
            "source", "index", "replay", "unit", "channel", "port", "eighth", "batch", "entry",
            "name",
        ];
        cols = if t.header.len() <= 12 {
            t.header.clone()
        } else {
            let mut v: Vec<String> = Vec::new();
            for c in TELLS
                .into_iter()
                .chain(["span_us", "wall_us", "work_us"])
                .chain(named.iter().copied())
                .chain(["label"])
            {
                let known = trace.is_some() && c == "source";
                if t.has(c) && !known && !v.iter().any(|x| x == c) {
                    v.push(c.into());
                }
            }
            // The label last, where it can be long.
            v.retain(|c| c != "label");
            v.extend(t.has("label").then(|| "label".into()));
            v
        };
    }
    let cells: Vec<Vec<String>> = kept
        .iter()
        .map(|r| cols.iter().map(|c| t.text(r, c).to_string()).collect())
        .collect();
    let mut body = table(&cols, &cells, shape, "rows");
    if !shape.tsv {
        let _ = write!(body, "{} of {} rows match", kept.len(), t.rows.len());
        // Replays repeat one another, so their middle says more than their sum.
        let repeats = t.has("replay");
        let sums: Vec<String> = cols
            .iter()
            .filter(|c| adds_up(c))
            .map(|c| {
                let v: Vec<f64> = kept.iter().filter_map(|r| t.num(r, c)).collect();
                let v = if repeats { median(v) } else { v.iter().sum() };
                format!("{c} {}", number(v))
            })
            .collect();
        if !sums.is_empty() && kept.len() > 1 {
            let how = if repeats { "the median" } else { "the sum" };
            let _ = write!(body, "; {how} of all of them: {}", sums.join(", "));
        }
        body.push('\n');
        if q.cols.is_empty() && cols.len() < t.header.len() {
            let _ = writeln!(
                body,
                "{} other columns: --columns lists them, --cols a,b picks",
                t.header.len() - cols.len()
            );
        }
    }
    Ok(Answer { head, body })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
