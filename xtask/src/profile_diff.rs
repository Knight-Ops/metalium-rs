//! `cargo xtask profile-diff`: two profiles of the profile mode (`TT_PROFILE`) against each other,
//! trace by trace: the time a replay takes with the time before it, which of the two the difference
//! sits in, and which ops appeared, vanished or changed.
//!
//! A profile samples a trace's ops in windows, so an op missing from one may only not have been
//! sampled. The traces are therefore laid against each other by the ops' indices, with those not
//! sampled as unknowns ([`lay`]), and only what both sides measured whole is compared in time.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::cli::{Args, Command};
use crate::profile::tsv::{holding, median, summary_ops, Names, Tsv};
use crate::profile::CARD_READ_GBPS;

pub const COMMAND: Command = Command {
    name: "profile-diff",
    takes: 2..=2,
    valued: &[],
    bare: &[],
    help: Some(USAGE),
};

const USAGE: &str = "\
usage: cargo xtask profile-diff <A dir> <B dir>

  Two profiles (a TT_PROFILE directory, or one chip's below it) against each other, B less A:
  each trace's time a replay with the time before it, the programs put back, where the difference
  sits, and the ops that were replaced or changed. Markdown on stdout.";

#[derive(Clone, Debug, Default, PartialEq)]
struct Op {
    label: String,
    what: String,
    units: f64,
    span_us: f64,
    read: f64,
    write: f64,
    reads: f64,
    /// Of `read`, the bytes whose addresses are known: what `distinct` is counted of.
    placed: f64,
    /// Distinct bytes read and written, where recorded.
    distinct: Option<[f64; 2]>,
}

impl Op {
    fn key(&self) -> (&str, &str) {
        (&self.label, &self.what)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Replay {
    wall_us: f64,
    lead_us: f64,
    put_back: f64,
}

#[derive(Clone, Debug, Default)]
struct Trace {
    /// Every op of the trace by index, `None` where no replay sampled it.
    ops: Vec<Option<Op>>,
    replays: Vec<Replay>,
    /// The host's phases a replay, where recorded: name, mean us.
    phases: Vec<(String, f64)>,
}

impl Trace {
    fn sampled(&self) -> usize {
        self.ops.iter().flatten().count()
    }

    fn median(&self, f: impl Fn(&Replay) -> f64) -> f64 {
        median(self.replays.iter().map(f).collect())
    }
}

/// The directories under `dir` that hold an `ops.tsv`, by their path below it.
fn chips(dir: &Path) -> Result<BTreeMap<String, PathBuf>, String> {
    let found = holding(dir, "ops.tsv", u32::MAX);
    if found.is_empty() {
        return Err(format!("no ops.tsv under {}", dir.display()));
    }
    let name = |d: &Path| d.strip_prefix(dir).unwrap_or(d).display().to_string();
    Ok(found.into_iter().map(|d| (name(&d), d)).collect())
}

fn read(dir: &Path) -> Result<BTreeMap<String, Trace>, String> {
    let mut out = profile(
        &Tsv::read(&dir.join("ops.tsv"))?,
        &Tsv::read(&dir.join("replays.tsv"))?,
    );
    // A profile without `trace_ops` says it in its summary only.
    let summary = std::fs::read_to_string(dir.join("summary.md")).unwrap_or_default();
    for (trace, ops) in summary_ops(&summary) {
        if let Some(t) = out.get_mut(&trace).filter(|t| t.ops.len() < ops) {
            t.ops.resize(ops, None);
        }
    }
    Ok(out)
}

/// The traces of a profile from its two files. An eager op is no trace's.
fn profile(ops: &Tsv, replays: &Tsv) -> BTreeMap<String, Trace> {
    let mut out: BTreeMap<String, Trace> = BTreeMap::new();
    let mut names = Names::default();
    for r in &ops.rows {
        let source = ops.text(r, "source");
        let Some(index) = ops.num(r, "index").map(|i| i as usize) else {
            continue;
        };
        if source == "eager" {
            continue;
        }
        let n = |c: &str| ops.num(r, c).unwrap_or(0.0);
        let t = out.entry(names.of(source, index)).or_default();
        if t.ops.len() <= index {
            t.ops.resize(index + 1, None);
        }
        let distinct = ops
            .num(r, "distinct_read_bytes")
            .zip(ops.num(r, "distinct_write_bytes"));
        t.ops[index] = Some(Op {
            label: ops.text(r, "label").to_string(),
            what: ops.text(r, "what").to_string(),
            units: n("units"),
            span_us: n("span_us"),
            read: n("read_bytes") - n("program_bytes"),
            write: n("write_bytes"),
            reads: n("reads"),
            placed: n("read_bytes") - n("program_bytes") - n("hidden_read_bytes"),
            distinct: distinct.map(|(r, w)| [r, w]),
        });
    }
    let mut phases: Vec<&String> = replays
        .header
        .iter()
        .filter(|c| c.starts_with("host_") && c.ends_with("_us") && *c != "host_us")
        .collect();
    phases.sort();
    let mut names = Names::default();
    for r in &replays.rows {
        let n = |c: &str| replays.num(r, c).unwrap_or(0.0);
        let name = names.of(replays.text(r, "source"), n("replay") as usize);
        let t = out.entry(name).or_default();
        // A window ends where the trace does, at the latest.
        let hi = n("hi").max(n("trace_ops")) as usize;
        if t.ops.len() < hi {
            t.ops.resize(hi, None);
        }
        // Without a wall time the replay was not measured.
        if replays.num(r, "wall_us").is_none() {
            continue;
        }
        t.replays.push(Replay {
            wall_us: n("wall_us"),
            lead_us: n("lead_us"),
            put_back: n("restore_mover_bytes") + n("restore_host_bytes"),
        });
        if t.phases.is_empty() {
            t.phases = phases.iter().map(|p| (p.to_string(), 0.0)).collect();
        }
        for (name, us) in &mut t.phases {
            *us += n(name);
        }
    }
    for t in out.values_mut() {
        let n = t.replays.len().max(1) as f64;
        t.phases.iter_mut().for_each(|(_, us)| *us /= n);
    }
    out
}

/// One step of the two traces laid side by side: an op of each, or of one only.
type Step = (Option<usize>, Option<usize>);

/// Lay `a` against `b` op by op, in order. Two sampled ops stand together only if they are the same
/// (label and kernels); one that was not sampled may be any. Beginning to skip ops costs more
/// than a wrong guess about an unknown gains, so a run of unsampled ops stays where its
/// neighbours put it, and repeated layers are not matched one layer off.
fn lay<T: PartialEq>(a: &[Option<T>], b: &[Option<T>]) -> Vec<Step> {
    const SAME: i32 = 10;
    const OPEN: i32 = -15;
    const SKIP: i32 = -1;
    const NONE: i32 = i32::MIN / 2;
    let (n, m) = (a.len(), b.len());
    let w = m + 1;
    // Three tables: ending in a pair, in a skip of `a`, in a skip of `b`. Scores by row, the way
    // taken into each kept whole.
    let mut from = vec![[0u8; 3]; (n + 1) * w];
    let mut above = vec![[NONE; 3]; w];
    for i in 0..=n {
        let mut row = vec![[NONE; 3]; w];
        for j in 0..=m {
            if i == 0 && j == 0 {
                row[0] = [0, NONE, NONE];
                continue;
            }
            let best = |s: [i32; 3], open: [i32; 3]| {
                let of = |k: usize| s[k] + open[k];
                // The first of equals: a pair over a skip.
                let k = (1..3).fold(0, |k, l| if of(l) > of(k) { l } else { k });
                (of(k), k as u8)
            };
            let at = &mut from[i * w + j];
            if i > 0 && j > 0 {
                let gain = match (&a[i - 1], &b[j - 1]) {
                    (Some(x), Some(y)) if x == y => Some(SAME),
                    (Some(_), Some(_)) => None,
                    _ => Some(0),
                };
                if let Some(gain) = gain {
                    let (s, k) = best(above[j - 1], [0; 3]);
                    row[j][0] = s + gain;
                    at[0] = k;
                }
            }
            if i > 0 {
                let (s, k) = best(above[j], [OPEN, 0, OPEN]);
                row[j][1] = s + SKIP;
                at[1] = k;
            }
            if j > 0 {
                // After a skip of `a` it is the same change: ops replaced, opened once.
                let (s, k) = best(row[j - 1], [OPEN, 0, 0]);
                row[j][2] = s + SKIP;
                at[2] = k;
            }
        }
        above = row;
    }
    let end = above[m];
    let mut k = (1..3).fold(0, |k, l| if end[l] > end[k] { l } else { k });
    let (mut i, mut j, mut out) = (n, m, Vec::new());
    while i > 0 || j > 0 {
        let next = from[i * w + j][k] as usize;
        match k {
            0 => {
                (i, j) = (i - 1, j - 1);
                out.push((Some(i), Some(j)));
            }
            1 => {
                i -= 1;
                out.push((Some(i), None));
            }
            _ => {
                j -= 1;
                out.push((None, Some(j)));
            }
        }
        k = next;
    }
    out.reverse();
    out
}

/// Ops of one side that stand where the other has others, or none.
#[derive(Debug, Default, PartialEq)]
struct Side {
    from: usize,
    count: usize,
    sampled: usize,
    us: f64,
    read: f64,
    write: f64,
    placed: f64,
    distinct: Option<[f64; 2]>,
    names: Vec<String>,
}

impl Side {
    fn of(ops: &[Option<Op>], at: &[usize]) -> Side {
        let known: Vec<&Op> = at.iter().filter_map(|&i| ops[i].as_ref()).collect();
        let mut names: Vec<String> = Vec::new();
        for o in &known {
            let name = if o.label.is_empty() {
                &o.what
            } else {
                &o.label
            };
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        // Several ops' distinct bytes add up only as each op's own.
        let distinct = known
            .iter()
            .map(|o| o.distinct)
            .try_fold([0.0; 2], |s, d| d.map(|d| [s[0] + d[0], s[1] + d[1]]));
        Side {
            from: at.first().copied().unwrap_or(0),
            count: at.len(),
            sampled: known.len(),
            us: known.iter().fold(0.0, |s, o| s + o.span_us),
            read: known.iter().fold(0.0, |s, o| s + o.read),
            write: known.iter().fold(0.0, |s, o| s + o.write),
            placed: known.iter().fold(0.0, |s, o| s + o.placed),
            distinct,
            names,
        }
    }

    fn whole(&self) -> bool {
        self.sampled == self.count
    }

    fn name(&self) -> String {
        match self.count {
            0 => "no op".into(),
            1 => format!("op {}", self.from),
            n => format!("ops {} to {} ({n})", self.from, self.from + n - 1),
        }
    }

    fn describe(&self) -> String {
        if self.count == 0 {
            return self.name();
        }
        let mut s = format!("{}: {}", self.name(), self.names.join(", "));
        if !self.whole() {
            s += &format!(" ({} of {} sampled)", self.sampled, self.count);
        }
        s
    }

    fn times_over(&self) -> String {
        match self.distinct {
            Some([r, _]) if r > 0.0 => format!("{:.1}", self.placed / r),
            Some(_) => "-".into(),
            None => "not recorded".into(),
        }
    }
}

/// One op of two profiles, with its index in each.
struct Pair<'a> {
    a: (usize, &'a Op),
    b: (usize, &'a Op),
}

impl Pair<'_> {
    /// What `b` takes more than `a`.
    fn more_us(&self) -> f64 {
        self.b.1.span_us - self.a.1.span_us
    }
}

/// What two profiles of one trace differ by.
struct Difference<'a> {
    /// Ops of one side that stand for others, or none, of the other.
    replaced: Vec<(Side, Side)>,
    /// Ops both sampled.
    same: Vec<Pair<'a>>,
    /// Ops only one of them sampled, where the other has one too: indices in `a`, and in `b`.
    alone: [Vec<usize>; 2],
}

fn difference<'a>(a: &'a Trace, b: &'a Trace) -> Difference<'a> {
    let key = |t: &Trace| -> Vec<Option<(String, String)>> {
        t.ops
            .iter()
            .map(|o| {
                o.as_ref()
                    .map(|o| (o.key().0.to_string(), o.key().1.to_string()))
            })
            .collect()
    };
    let steps = lay(&key(a), &key(b));
    let mut d = Difference {
        replaced: Vec::new(),
        same: Vec::new(),
        alone: Default::default(),
    };
    let (mut gone, mut come) = (Vec::new(), Vec::new());
    for step in steps.into_iter().map(Some).chain([None]) {
        match step {
            Some((Some(i), None)) => gone.push(i),
            Some((None, Some(j))) => come.push(j),
            pair => {
                if !gone.is_empty() || !come.is_empty() {
                    d.replaced
                        .push((Side::of(&a.ops, &gone), Side::of(&b.ops, &come)));
                    gone.clear();
                    come.clear();
                }
                if let Some((Some(i), Some(j))) = pair {
                    match (&a.ops[i], &b.ops[j]) {
                        (Some(x), Some(y)) => d.same.push(Pair {
                            a: (i, x),
                            b: (j, y),
                        }),
                        (Some(_), None) => d.alone[0].push(i),
                        (None, Some(_)) => d.alone[1].push(j),
                        (None, None) => {}
                    }
                }
            }
        }
    }
    d
}

fn mb(bytes: f64) -> f64 {
    bytes / 1e6
}

/// Why `new` takes longer than `old`, from their bytes alone; empty where bytes do not say.
fn because(old: &Side, new: &Side) -> String {
    let moved = |s: &Side| s.read + s.write;
    let floor = moved(new) / (CARD_READ_GBPS * 1e3);
    if new.us <= old.us || moved(new) < 1.5 * moved(old) || floor < 0.3 * new.us {
        return String::new();
    }
    let mut s = format!(
        "It reads {:.1} MB where those it stands for read {:.1} MB, and moving them alone takes \
         {:.0} us of its {:.0} us at the card's full rate.",
        mb(new.read),
        mb(old.read),
        floor,
        new.us
    );
    match new.distinct {
        Some([r, _]) if r > 0.0 && new.placed > 2.0 * r => {
            s += &format!(
                " They are the same {:.1} MB, {:.1} times over.",
                mb(r),
                new.placed / r
            );
        }
        None if new.write > 0.0 && new.read > 4.0 * new.write => {
            s += &format!(
                " It writes {:.1} MB, so it reads {:.1} bytes for each it writes: most likely the \
                 same bytes many times (distinct bytes are not recorded in this profile).",
                mb(new.write),
                new.read / new.write
            );
        }
        _ => {}
    }
    s
}

/// What B does to a trace `name` of A: the replay as a whole, then the causes, then op by op.
fn report(name: &str, a: &Trace, b: &Trace) -> String {
    let mut out = format!("## {name}\n\n");
    if a.replays.is_empty() || b.replays.is_empty() {
        return out + "no measured replay in one of them\n\n";
    }
    let d = difference(a, b);
    let replay = Replays::of(a, b);
    out += &replay.table(a, b);
    out += &where_it_sits(a, b, &d, &replay);
    out += &sampled_in_one(a, b, &d);
    out += &replaced(&d);
    out += &most_changed(&d);
    out += &phases(a, b);
    out + "\n"
}

/// The medians of the two sides' replays, (A, B).
struct Replays {
    /// us.
    wall: (f64, f64),
    /// Unit 0's wait before the replay, us.
    lead: (f64, f64),
    /// Bytes of programs put back before it.
    back: (f64, f64),
}

impl Replays {
    fn of(a: &Trace, b: &Trace) -> Self {
        let pair = |f: &dyn Fn(&Replay) -> f64| (a.median(f), b.median(f));
        Replays {
            wall: pair(&|r| r.wall_us),
            lead: pair(&|r| r.lead_us),
            back: pair(&|r| r.put_back),
        }
    }

    /// The replay with the time before it.
    fn both(&self) -> (f64, f64) {
        (self.wall.0 + self.lead.0, self.wall.1 + self.lead.1)
    }

    fn table(&self, a: &Trace, b: &Trace) -> String {
        let back = self.back;
        let mut out = String::new();
        out += "| a replay (medians) | A | B | B less A |\n|---|--:|--:|--:|\n";
        for (what, (x, y)) in [
            ("unit 0 waiting before it, us", self.lead),
            ("the replay, us", self.wall),
            ("together, us", self.both()),
            (
                "programs put back before it, KB",
                (back.0 / 1e3, back.1 / 1e3),
            ),
        ] {
            out += &format!("| {what} | {x:.1} | {y:.1} | {:+.1} |\n", y - x);
        }
        out += &format!(
            "| replays measured | {} | {} | |\n| ops sampled | {} of {} | {} of {} | |\n",
            a.replays.len(),
            b.replays.len(),
            a.sampled(),
            a.ops.len(),
            b.sampled(),
            b.ops.len()
        );
        out
    }
}

/// How much slower B is and why: each cause in us, the largest first, and what they leave unexplained.
fn where_it_sits(a: &Trace, b: &Trace, d: &Difference<'_>, replay: &Replays) -> String {
    let Replays { wall, lead, back } = replay;
    let (dl, dw) = (lead.1 - lead.0, wall.1 - wall.0);
    let total = dl + dw;
    let mut out = format!(
        "\n### Where the difference sits\n\nB takes {total:+.0} us a replay ({:+.1}%): {dl:+.0} us before the replay and {dw:+.0} us in \
         it.\n\n",
        100.0 * total / replay.both().0.max(1e-9)
    );
    let mut causes: Vec<(f64, String)> = Vec::new();
    if dl.abs() >= 1.0 {
        let grew = back.1 - back.0;
        causes.push((
            dl,
            if grew.abs() >= 1.0 && (grew > 0.0) == (dl > 0.0) {
                format!(
                    "before the replay: {:.1} KB of programs are put back against {:.1} KB. The \
                     profile's summary says which and why, if it is recent enough.",
                    back.1 / 1e3,
                    back.0 / 1e3
                )
            } else {
                "before the replay, and not from programs put back: see the host's phases.".into()
            },
        ));
    }
    let mut partly = Vec::new();
    for (old, new) in &d.replaced {
        if !old.whole() || !new.whole() {
            partly.push((old, new));
            continue;
        }
        causes.push((
            new.us - old.us,
            format!(
                "{} in B in place of {} in A. {}",
                new.describe(),
                old.describe(),
                because(old, new)
            ),
        ));
    }
    let same: f64 = d.same.iter().map(Pair::more_us).sum();
    causes.push((
        same,
        format!(
            "the {} ops both have and both sampled, together.",
            d.same.len()
        ),
    ));
    let known: f64 = causes.iter().map(|(us, _)| us).sum();
    causes.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    for (us, why) in causes.iter().take(12) {
        out += &format!("- {us:+.0} us: {}\n", why.trim_end());
    }
    if causes.len() > 12 {
        let rest: f64 = causes[12..].iter().map(|(us, _)| us).sum();
        out += &format!("- {rest:+.0} us: {} smaller changes.\n", causes.len() - 12);
    }
    out += &format!(
        "- {:+.0} us: not explained. Ops not sampled in one of them are in it, and units that \
         overlap from op to op.\n",
        total - known
    );
    if a.sampled() < a.ops.len() || b.sampled() < b.ops.len() {
        out += &format!(
            "\nA sampled {} of its {} ops and B {} of {}, not the same ones, so their summed op \
             times must not be compared.\n",
            a.sampled(),
            a.ops.len(),
            b.sampled(),
            b.ops.len()
        );
    }
    out + &partly_sampled(&partly)
}

/// The ops replaced that one side did not sample whole.
fn partly_sampled(partly: &[(&Side, &Side)]) -> String {
    if partly.is_empty() {
        return String::new();
    }
    let mut out =
        String::from("\nReplaced too, but not sampled whole, so in none of the figures above:\n\n");
    for (old, new) in partly.iter().take(12) {
        out += &format!(
            "- {} in B ({:.0} us sampled, {:.1} MB read) in place of {} in A ({:.0} us sampled, \
             {:.1} MB read).\n",
            new.describe(),
            new.us,
            mb(new.read),
            old.describe(),
            old.us,
            mb(old.read)
        );
    }
    out
}

fn sampled_in_one(a: &Trace, b: &Trace, d: &Difference<'_>) -> String {
    let mut out = String::new();
    let mut alone: Vec<(&str, usize, &Op)> = [("A", a), ("B", b)]
        .into_iter()
        .zip(&d.alone)
        .flat_map(|((side, t), at)| {
            at.iter()
                .filter_map(move |&i| t.ops[i].as_ref().map(|o| (side, i, o)))
        })
        .collect();
    if !alone.is_empty() {
        alone.sort_by(|x, y| y.2.span_us.total_cmp(&x.2.span_us));
        out += "\nSampled in one of them only, the longest (what the other spends there is not \
                known):\n\n";
        for (side, i, o) in alone.iter().take(6) {
            out += &format!(
                "- {side}'s op {i}, {}: {:.0} us, {:.1} MB read and {:.1} MB written.\n",
                o.label,
                o.span_us,
                mb(o.read),
                mb(o.write)
            );
        }
    }
    out
}

fn replaced(d: &Difference<'_>) -> String {
    if d.replaced.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "\n### Ops replaced\n\n\
            | in A | in B | A us | B us | B less A | A read MB | B read MB | A times over | B \
            times over |\n|---|---|--:|--:|--:|--:|--:|--:|--:|\n",
    );
    let mut by: Vec<&(Side, Side)> = d.replaced.iter().collect();
    by.sort_by(|x, y| {
        let of = |(o, n): &(Side, Side)| (o.whole() && n.whole(), (n.us - o.us).abs());
        let (x, y) = (of(x), of(y));
        y.0.cmp(&x.0).then(y.1.total_cmp(&x.1))
    });
    for (old, new) in by.into_iter().take(25) {
        let diff = if old.whole() && new.whole() {
            format!("{:+.1}", new.us - old.us)
        } else {
            "partly sampled".into()
        };
        out += &format!(
            "| {} | {} | {:.1} | {:.1} | {diff} | {:.1} | {:.1} | {} | {} |\n",
            old.describe(),
            new.describe(),
            old.us,
            new.us,
            mb(old.read),
            mb(new.read),
            old.times_over(),
            new.times_over()
        );
    }
    out
}

fn most_changed(d: &Difference<'_>) -> String {
    let mut moved: Vec<&Pair<'_>> = d.same.iter().collect();
    moved.sort_by(|x, y| y.more_us().abs().total_cmp(&x.more_us().abs()));
    let mut out = String::from(
        "\n### Ops both have, the most changed\n\n\
            | A op | B op | label | kernels | A us | B us | B less A | A read MB | B read MB |\n\
            |--:|--:|---|---|--:|--:|--:|--:|--:|\n",
    );
    for pair in moved.iter().take(15) {
        let Pair {
            a: (i, x),
            b: (j, y),
        } = pair;
        out += &format!(
            "| {i} | {j} | {} | {} | {:.1} | {:.1} | {:+.1} | {:.1} | {:.1} |\n",
            x.label,
            x.what,
            x.span_us,
            y.span_us,
            pair.more_us(),
            mb(x.read),
            mb(y.read)
        );
    }
    out
}

/// The host's time.
fn phases(a: &Trace, b: &Trace) -> String {
    if a.phases.is_empty() || b.phases.is_empty() {
        return "\nThe host's time by phase is not recorded in both profiles.\n".into();
    }
    let mut out = String::from(
        "\n### The host's time a replay, by phase (means)\n\n\
            | phase | A us | B us | B less A |\n|---|--:|--:|--:|\n",
    );
    for ((name, x), (_, y)) in a.phases.iter().zip(&b.phases) {
        if *x > 0.0 || *y > 0.0 {
            let name = name.trim_start_matches("host_").trim_end_matches("_us");
            out += &format!("| {name} | {x:.1} | {y:.1} | {:+.1} |\n", y - x);
        }
    }
    out
}

/// `cargo xtask profile-diff`.
pub fn run(args: &Args) -> Result<(), String> {
    let (a, b) = (
        chips(Path::new(&args.own[0]))?,
        chips(Path::new(&args.own[1]))?,
    );
    // One chip a side is compared whatever its directory is called.
    let only = |chips: &BTreeMap<String, PathBuf>| match chips.len() {
        1 => chips.values().next().cloned(),
        _ => None,
    };
    let pairs: Vec<(&str, PathBuf, PathBuf)> = match (only(&a), only(&b)) {
        (Some(a), Some(b)) => vec![("", a, b)],
        _ => a
            .iter()
            .filter_map(|(n, p)| b.get(n).map(|q| (n.as_str(), p.clone(), q.clone())))
            .collect(),
    };
    if pairs.is_empty() {
        return Err("no chip's directory is in both profiles".into());
    }
    for (name, pa, pb) in pairs {
        if !name.is_empty() {
            println!("# {name}\n");
        }
        println!("A: {}\nB: {}\n", pa.display(), pb.display());
        let (ta, tb) = (read(&pa)?, read(&pb)?);
        for (trace, x) in &ta {
            match tb.get(trace) {
                Some(y) => print!("{}", report(trace, x, y)),
                None => println!("## {trace}\n\nonly in A\n"),
            }
        }
        for trace in tb.keys().filter(|t| !ta.contains_key(*t)) {
            println!("## {trace}\n\nonly in B\n");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ops(names: &str) -> Vec<Option<char>> {
        names.chars().map(|c| (c != '?').then_some(c)).collect()
    }

    /// Repeated layers (`xyz` thrice) with holes in the sampling: the one op that replaced two
    /// is found where it is, and no layer is laid against the next.
    #[test]
    fn layers_are_not_laid_one_off_where_ops_were_not_sampled() {
        let steps = lay(&ops("xyzx??xyz"), &ops("x??xyzxMz"));
        let gone: Vec<_> = steps.iter().filter(|s| s.1.is_none()).collect();
        let come: Vec<_> = steps.iter().filter(|s| s.0.is_none()).collect();
        assert_eq!(gone, [&(Some(7), None)]);
        assert_eq!(come, [&(None, Some(7))]);
        assert!(steps.contains(&(Some(8), Some(8))));
        // Two ops for one, in the middle layer.
        let steps = lay(&ops("xyzwxyzwxyzw"), &ops("xyzwxMwxyzw"));
        assert!(steps.contains(&(Some(8), Some(7))), "{steps:?}");
        assert!(steps.contains(&(Some(4), Some(4))), "{steps:?}");
        assert!(steps.contains(&(None, Some(5))), "{steps:?}");
    }

    fn tsv(rows: &[String], head: &str) -> Tsv {
        Tsv::parse("t.tsv", &format!("{head}\n{}", rows.join("\n")))
    }

    const OPS: &str = "source\tindex\tlabel\twhat\tunits\tspan_us\tread_bytes\twrite_bytes\treads";
    const REPLAYS: &str =
        "source\treplay\tlo\thi\twall_us\tlead_us\trestore_mover_bytes\trestore_host_bytes";

    fn op(i: usize, label: &str, us: f64, read: f64) -> String {
        format!("Step\t{i}\t{label}\tk\t120\t{us}\t{read}\t8400000\t10")
    }

    /// Both causes are named by themselves: programs put back before the replay, and one op that
    /// reads more than the several it replaced. An op that only went unsampled is neither.
    #[test]
    fn both_causes_of_a_slower_replay_are_named() {
        let a = profile(
            &tsv(
                &[
                    op(0, "first", 10.0, 1e6),
                    op(1, "mean", 60.0, 20e6),
                    op(2, "div", 40.0, 30e6),
                    op(3, "last", 10.0, 1e6),
                    op(4, "unseen", 5.0, 1e6),
                ],
                OPS,
            ),
            &tsv(&["Step\t0\t0\t5\t500\t0\t0\t0".into()], REPLAYS),
        );
        let b = profile(
            &tsv(
                &[
                    op(0, "first", 10.0, 1e6),
                    op(1, "norm", 600.0, 280e6),
                    op(2, "last", 12.0, 1e6),
                ],
                OPS,
            ),
            &tsv(&["Step\t0\t0\t4\t1010\t1000\t114280\t0".into()], REPLAYS),
        );
        let out = report("Step", &a["Step"], &b["Step"]);
        assert!(out.contains("| ops sampled | 5 of 5 | 3 of 4 |"), "{out}");
        assert!(
            out.contains("+1000 us before the replay and +510 us in it"),
            "{out}"
        );
        assert!(
            out.contains("- +1000 us: before the replay: 114.3 KB of programs are put back"),
            "{out}"
        );
        assert!(
            out.contains("- +500 us: op 1: norm in B in place of ops 1 to 2 (2): mean, div in A"),
            "{out}"
        );
        assert!(out.contains("reads 280.0 MB where those"), "{out}");
        assert!(out.contains("33.3 bytes for each it writes"), "{out}");
        assert!(out.contains("- +2 us: the 2 ops both have"), "{out}");
        assert!(out.contains("- +8 us: not explained"), "{out}");
        assert_eq!(out.matches("unseen").count(), 1, "{out}");
        assert!(out.contains("- A's op 4, unseen: 5 us"), "{out}");
        assert!(
            out.contains("A sampled 5 of its 5 ops and B 3 of 4"),
            "{out}"
        );
        // The other way round nothing is blamed on bytes: the several read less and are faster.
        let back = report("Step", &b["Step"], &a["Step"]);
        assert!(
            back.contains("- -500 us: ops 1 to 2 (2): mean, div in B"),
            "{back}"
        );
        assert!(!back.contains("at the card's full rate"), "{back}");
    }

    /// Where the distinct bytes are recorded, the report says how many times over they are read.
    #[test]
    fn recorded_distinct_bytes_say_how_often_they_are_read() {
        let head = format!("{OPS}\tdistinct_read_bytes\tdistinct_write_bytes");
        let t = |label: &str, us: f64, read: f64| {
            let row = format!("{}\t8400000\t8400000", op(0, label, us, read));
            profile(
                &tsv(&[row], &head),
                &tsv(&["Step\t0\t0\t1\t500\t0\t0\t0".into()], REPLAYS),
            )
        };
        let out = report(
            "Step",
            &t("a", 100.0, 8.4e6)["Step"],
            &t("b", 600.0, 277.2e6)["Step"],
        );
        assert!(
            out.contains("They are the same 8.4 MB, 33.0 times over."),
            "{out}"
        );
    }

    /// Four models' chunk traces go by one name: they stay four.
    #[test]
    fn traces_of_one_name_are_kept_apart() {
        let rows = [
            op(0, "a", 1.0, 0.0),
            op(1, "b", 1.0, 0.0),
            op(0, "c", 1.0, 0.0),
        ];
        let replays = ["Step\t0\t0\t2\t5\t0\t0\t0", "Step\t1\t0\t2\t7\t0\t0\t0"];
        let mut replays: Vec<String> = replays.map(String::from).into();
        replays.push("Step\t0\t0\t1\t9\t0\t0\t0".into());
        let t = profile(&tsv(&rows, OPS), &tsv(&replays, REPLAYS));
        assert_eq!(t.keys().collect::<Vec<_>>(), ["Step", "Step #2"]);
        assert_eq!((t["Step"].ops.len(), t["Step"].replays.len()), (2, 2));
        assert_eq!((t["Step #2"].ops.len(), t["Step #2"].replays.len()), (1, 1));
    }
}
