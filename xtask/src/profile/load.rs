//! A profile folder on disk: finding it, its traces, and how much of each it covers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::tsv::{holding, median, summary_ops, Names, Tsv};

/// The share of a replay's time under which its profile is called partial:
/// `tt_kernels::profile_mode::COVERED_SHARE`, so this and `summary.md` warn alike.
const COVERED_SHARE: f64 = 0.9;

/// The name `ops.tsv` gives ops run outside a trace.
pub(super) const EAGER: &str = "eager";

/// A run's directory under `target/silicon/profile/`, and the profiles in it (one a test and chip).
pub(super) struct Run {
    pub(super) id: String,
    pub(super) dir: PathBuf,
    pub(super) chips: Vec<PathBuf>,
}

/// The runs under `root`, newest first. Runs are named by their start in Unix seconds; one named
/// otherwise comes last.
pub(super) fn runs(root: &Path) -> Vec<Run> {
    let mut out: Vec<Run> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_dir())
        .map(|e| Run {
            id: e.file_name().to_string_lossy().into_owned(),
            chips: holding(&e.path(), "ops.tsv", 4),
            dir: e.path(),
        })
        .collect();
    out.sort_by(|a, b| {
        let key = |r: &Run| r.id.parse::<u64>().unwrap_or(0);
        key(b).cmp(&key(a)).then(a.id.cmp(&b.id))
    });
    out
}

/// The profiles `what` names: a run's id under `root`, `latest`, or a path to any folder that holds
/// one. `chip` keeps those with that text in their path below the run (`chip1`, a test's name).
pub(super) fn find(root: &Path, what: &str, chip: Option<&str>) -> Result<Vec<PathBuf>, String> {
    let (dir, found) = if what == "latest" {
        let run = runs(root).into_iter().find(|r| !r.chips.is_empty());
        let run = run.ok_or_else(|| format!("no profile under {}", root.display()))?;
        (run.dir, run.chips)
    } else {
        let run = root.join(what);
        let by_id = !what.is_empty() && !what.contains('/') && run.is_dir();
        let dir = if by_id { run } else { PathBuf::from(what) };
        if !dir.is_dir() {
            return Err(format!(
                "no profile `{what}`: not a run under {} (`profile ls` lists them) and not a folder",
                root.display()
            ));
        }
        let found = holding(&dir, "ops.tsv", 5);
        (dir, found)
    };
    if found.is_empty() {
        return Err(format!("no ops.tsv in or below {}", dir.display()));
    }
    let below = |p: &Path| p.strip_prefix(&dir).unwrap_or(p).display().to_string();
    let Some(chip) = chip else {
        return Ok(found);
    };
    let names: Vec<String> = found.iter().map(|p| below(p)).collect();
    let kept: Vec<PathBuf> = found
        .into_iter()
        .filter(|p| below(p).contains(chip))
        .collect();
    if kept.is_empty() {
        return Err(format!(
            "no profile here has `{chip}` in its path; there are:\n  {}",
            names.join("\n  ")
        ));
    }
    Ok(kept)
}

/// [`find`], where one profile is needed.
pub(super) fn find_one(root: &Path, what: &str, chip: Option<&str>) -> Result<PathBuf, String> {
    let mut found = find(root, what, chip)?;
    if found.len() > 1 {
        let names: Vec<String> = found.iter().map(|p| p.display().to_string()).collect();
        return Err(format!(
            "{} profiles here; pick one with --chip <part of its path>:\n  {}",
            names.len(),
            names.join("\n  ")
        ));
    }
    Ok(found.remove(0))
}

/// One trace of a profile, or its eager ops.
#[derive(Default)]
pub(super) struct Trace {
    pub(super) name: String,
    /// Its rows in `ops.tsv`: the ops this profile timed.
    pub(super) rows: Vec<usize>,
    /// How many ops the trace has, where the profile says.
    pub(super) ops: Option<usize>,
    /// Those timed whole, by their barriers: their time is known and not what they spent it on.
    pub(super) whole: usize,
    /// Their spans, summed, us.
    pub(super) spans_us: f64,
    /// Each replay's time on the card, and the time before it, us.
    pub(super) walls: Vec<f64>,
    pub(super) leads: Vec<f64>,
}

impl Trace {
    /// A replay's median time on the card, us.
    pub(super) fn wall_us(&self) -> Option<f64> {
        (!self.walls.is_empty()).then(|| median(self.walls.clone()))
    }

    /// Whether ops or time are missing from what the profile shows of this trace.
    pub(super) fn partial(&self) -> bool {
        self.name != EAGER
            && (self.ops.is_none_or(|n| self.rows.len() < n)
                || self
                    .wall_us()
                    .is_none_or(|w| self.spans_us < COVERED_SHARE * w))
    }

    /// How much of the trace the profile covers: the first line of every answer about it.
    pub(super) fn coverage(&self) -> String {
        let ms = |us: f64| format!("{:.2}", us / 1e3);
        if self.name == EAGER {
            return format!(
                "{EAGER}: {} ops outside any trace, each timed alone, {} ms in all\n",
                self.rows.len(),
                ms(self.spans_us)
            );
        }
        let ops = self
            .ops
            .map_or_else(|| "an unrecorded number of".into(), |n| n.to_string());
        let mut s = format!(
            "{}: {} of {ops} ops timed, {} ",
            self.name,
            self.rows.len(),
            ms(self.spans_us)
        );
        match self.wall_us() {
            Some(w) => s += &format!("of {} ms a replay on the card\n", ms(w)),
            None => s += "ms (no replay was timed whole)\n",
        }
        if self.partial() {
            let share = self.wall_us().map_or(String::new(), |w| {
                format!(", {:.0}% of its time", 100.0 * self.spans_us / w)
            });
            s += &format!(
                "WARNING: partial{share}. Shares are of the timed ops; do not compare totals with \
                 another profile.\n"
            );
        }
        s
    }
}

/// One chip's profile: `ops.tsv` and its traces.
pub(super) struct Profile {
    pub(super) dir: PathBuf,
    pub(super) ops: Tsv,
    /// The eager ops first where there are any, then the traces in `ops.tsv`'s order.
    pub(super) traces: Vec<Trace>,
}

/// Which trace each row of `t` belongs to, by name ([`Names`]).
pub(super) fn trace_of_rows(t: &Tsv) -> Vec<String> {
    let mut names = Names::default();
    let count = ["index", "replay"].into_iter().find(|c| t.has(c));
    t.rows
        .iter()
        .map(|r| {
            let n = count.and_then(|c| t.num(r, c)).unwrap_or(0.0);
            names.of(t.text(r, "source"), n as usize)
        })
        .collect()
}

impl Profile {
    pub(super) fn load(dir: &Path) -> Result<Profile, String> {
        let at = |e: String| format!("{}: {e}", dir.display());
        let ops = Tsv::read(&dir.join("ops.tsv"))?;
        ops.need(&["source", "index", "label", "what", "span_us"])
            .map_err(at)?;
        let replays = Tsv::read(&dir.join("replays.tsv"))?;
        replays
            .need(&["source", "replay", "wall_us", "lead_us"])
            .map_err(at)?;
        let mut traces: Vec<Trace> = Vec::new();
        let mut at: BTreeMap<String, usize> = BTreeMap::new();
        let mut slot = |traces: &mut Vec<Trace>, name: String| -> usize {
            *at.entry(name.clone()).or_insert_with(|| {
                traces.push(Trace {
                    name,
                    ..Trace::default()
                });
                traces.len() - 1
            })
        };
        for (n, name) in trace_of_rows(&ops).into_iter().enumerate() {
            let i = slot(&mut traces, name);
            let (t, r) = (&mut traces[i], &ops.rows[n]);
            t.rows.push(n);
            t.spans_us += ops.num(r, "span_us").unwrap_or(0.0);
            t.whole += usize::from(ops.text(r, "timed") == "whole");
        }
        for (n, name) in trace_of_rows(&replays).into_iter().enumerate() {
            let i = slot(&mut traces, name);
            let (t, r) = (&mut traces[i], &replays.rows[n]);
            if let Some(ops) = replays.num(r, "trace_ops") {
                t.ops = t.ops.max(Some(ops as usize));
            }
            if let Some(wall) = replays.num(r, "wall_us") {
                t.walls.push(wall);
                t.leads.extend(replays.num(r, "lead_us"));
            }
        }
        if !replays.has("trace_ops") {
            let summary = std::fs::read_to_string(dir.join("summary.md")).unwrap_or_default();
            for (name, ops) in summary_ops(&summary) {
                if let Some(t) = traces.iter_mut().find(|t| t.name == name) {
                    t.ops = Some(ops);
                }
            }
        }
        Ok(Profile {
            dir: dir.to_path_buf(),
            ops,
            traces,
        })
    }

    /// One of the profile's other files.
    pub(super) fn file(&self, name: &str) -> Result<Tsv, String> {
        Tsv::read(&self.dir.join(name))
    }

    /// Every trace's name and coverage in brief, for an error or a file of all of them.
    pub(super) fn list(&self) -> String {
        self.traces
            .iter()
            .map(|t| format!("  {}", t.coverage().lines().next().unwrap_or("")))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The trace `want` names: its whole name, or a part only one has. Without a name, the only one.
    pub(super) fn trace(&self, want: Option<&str>) -> Result<&Trace, String> {
        let Some(want) = want else {
            let mut real = self.traces.iter().filter(|t| t.name != EAGER);
            return match (real.next(), real.next()) {
                (Some(t), None) => Ok(t),
                _ => Err(format!(
                    "pick a trace with --trace <name>:\n{}",
                    self.list()
                )),
            };
        };
        if let Some(t) = self.traces.iter().find(|t| t.name == want) {
            return Ok(t);
        }
        let part: Vec<&Trace> = self
            .traces
            .iter()
            .filter(|t| t.name.contains(want))
            .collect();
        match part[..] {
            [t] => Ok(t),
            [] => Err(format!(
                "no trace `{want}`; this profile has:\n{}",
                self.list()
            )),
            _ => Err(format!(
                "`{want}` is in several traces' names:\n{}",
                self.list()
            )),
        }
    }
}
