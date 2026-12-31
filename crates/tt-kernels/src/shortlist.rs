//! Each measured product's fastest candidates, kept for builds other than the one that timed them.
//!
//! A measured block choice (`crate::tensor::BlockStream::Measured`) is kept for later processes of
//! the same build alone (`crate::cache::build`: any change to the kernels' source is another key),
//! so every build of the kernels used to search again for every product a model asks about: a few
//! dozen candidates each, each captured and replayed. Most changes move none of those times.
//!
//! So a full search also keeps its fastest candidates and their times here, under a key that most
//! changes leave alone (`crate::cache::product`: the sources that make a product's programs and
//! jobs, the firmware and the knobs), and the next build times those alone. What it keeps is not
//! trusted, it is checked: only where every candidate takes the time it did, within [`MOVED`], is
//! the short list the answer. One that does not says the code under the product changed, and the
//! product is searched in full, as without a list. The choice is always this build's own times'.
//!
//! What a short list can miss is a change outside that key that makes a candidate off the list
//! faster and leaves every one on it as it was. The best of each kind of candidate is on the list
//! for that ([`best`]): a change to how a kind runs moves it.
//!
//! A list keeps the times of the search that made it, however many builds it answers, so small
//! drifts do not add up. A file that does not read is a miss, never an error.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use crate::cache::Fingerprint;

/// The fastest candidates kept of a search, beside the best of each kind. Of 225 pairs of searches
/// of one multi-row product by two runs (cards 0 and 1, 2026-12-24), the first's five fastest held
/// the second's choice in 95 of 100, and one within 5.8% of it in 98; three held one within 0.8%
/// in 95 and 11.4% in 98. The rest are searches that end on another peak each time they are run.
pub const KEPT: usize = 5;

/// How far a candidate's time may be from the one kept, a share of it, for the code to be taken
/// as unchanged. Between those runs one candidate's time moved by at most 8.2% in 98 of 100
/// (1,495 pairs), and 98 lists of 100 held within a tenth.
pub const MOVED: f64 = 0.10;

struct Lists {
    path: PathBuf,
    /// By kind and question: what the candidates were chosen among, and each one's time, us.
    kept: HashMap<String, (u64, Vec<(String, f64)>)>,
}

fn lists() -> MutexGuard<'static, Option<Lists>> {
    static LISTS: Mutex<Option<Lists>> = Mutex::new(None);
    LISTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Read the lists kept under `key` ([`crate::cache::product`] with the firmware images), and
/// append this process's there. Nothing with caches off. Returns the file.
pub fn use_file(key: Fingerprint) -> Option<PathBuf> {
    let path = crate::cache::root()?
        .join("shortlists")
        .join(format!("{}.tsv", key.hex()));
    let mut lists = lists();
    if lists.as_ref().is_some_and(|l| l.path == path) {
        return Some(path);
    }
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    // A later line of the same question is a later search's.
    let kept = text.lines().filter_map(decode).collect();
    *lists = Some(Lists {
        path: path.clone(),
        kept,
    });
    Some(path)
}

/// Forget every list read or made: what follows is searched in full. The file stays.
pub(crate) fn forget() {
    if let Some(l) = lists().as_mut() {
        l.kept.clear();
    }
}

/// What a search chose among: a list made from other candidates is not this search's.
pub(crate) fn among(candidates: impl Iterator<Item = String>) -> u64 {
    let f = candidates.fold(Fingerprint::new("candidates", 1), |f, c| f.with_str(&c));
    u64::from_str_radix(&f.hex(), 16).expect("sixteen hex digits")
}

/// The candidates kept for `question`, and their times, us, if they were chosen `among` these.
pub(crate) fn kept(question: &str, among: u64) -> Option<Vec<(String, f64)>> {
    let lists = lists();
    let (of, list) = lists.as_ref()?.kept.get(question)?;
    (*of == among).then(|| list.clone())
}

/// Keep `list` for `question`, here and in the file. A write that fails is reported once and the
/// lists dropped: the process measures as without them.
pub(crate) fn keep(question: String, among: u64, list: Vec<(String, f64)>) {
    let mut lists = lists();
    let Some(l) = lists.as_mut() else {
        return;
    };
    if list.is_empty() {
        return;
    }
    let line = encode(&question, among, &list);
    let written = (|| {
        use std::io::Write;
        if let Some(dir) = l.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // One write a line, so lines from processes appending at once do not interleave.
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&l.path)?
            .write_all(line.as_bytes())
    })();
    match written {
        Ok(()) => {
            l.kept.insert(question, (among, list));
        }
        Err(e) => {
            eprintln!(
                "tt-kernels: measured shortlists not kept in {} ({e}); this process goes on without",
                l.path.display()
            );
            *lists = None;
        }
    }
}

/// `question`, what was chosen among, and `candidate=us` each: tabs between, spaces between
/// candidates (none of which holds one).
fn encode(question: &str, among: u64, list: &[(String, f64)]) -> String {
    let list: Vec<String> = list.iter().map(|(c, us)| format!("{c}={us:?}")).collect();
    format!("{question}\t{among:016x}\t{}\n", list.join(" "))
}

type Line = (String, (u64, Vec<(String, f64)>));

/// A line [`encode`]d, or `None`: one entry that does not read drops the line, for a list short
/// of a candidate would pass for a whole one.
fn decode(line: &str) -> Option<Line> {
    let mut f = line.split('\t');
    let (question, among, list) = (f.next()?, f.next()?, f.next()?);
    if f.next().is_some() || among.len() != 16 {
        return None;
    }
    let among = u64::from_str_radix(among, 16).ok()?;
    let list = list
        .split(' ')
        .map(|e| {
            let (c, us) = e.split_once('=')?;
            let us: f64 = us.parse().ok()?;
            (!c.is_empty() && us.is_finite() && us > 0.0).then(|| (c.to_string(), us))
        })
        .collect::<Option<Vec<_>>>()?;
    Some((question.to_string(), (among, list)))
}

/// What a search keeps of `timed`: the [`KEPT`] fastest, then the fastest of each `kind` not
/// among them.
pub(crate) fn best<C: Copy, K: PartialEq>(
    timed: &[(C, f64)],
    kind: impl Fn(C) -> K,
) -> Vec<(C, f64)> {
    let mut ranked = timed.to_vec();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut out: Vec<(C, f64)> = Vec::new();
    for (i, &t) in ranked.iter().enumerate() {
        if i < KEPT || !out.iter().any(|o| kind(o.0) == kind(t.0)) {
            out.push(t);
        }
    }
    out
}

/// Whether every candidate of `was` is in `now` with the time it had, within [`MOVED`].
pub(crate) fn holds<C: PartialEq>(was: &[(C, f64)], now: &[(C, f64)]) -> bool {
    was.iter().all(|(c, before)| {
        now.iter()
            .find(|(n, _)| n == c)
            .is_some_and(|(_, us)| (us - before).abs() <= MOVED * before)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(l: &[(&str, f64)]) -> Vec<(String, f64)> {
        l.iter().map(|&(c, t)| (c.to_string(), t)).collect()
    }

    #[test]
    fn a_line_reads_back_as_written_and_a_damaged_one_does_not() {
        let l = list(&[
            ("2,8,4;pull:4", 12.25),
            ("none", 1e-3),
            ("block:1,4,2", 1600.0),
        ]);
        let line = encode("B Question { tiles: [1, 2, 3] }", 0xab, &l);
        let read = decode(line.trim_end_matches('\n')).unwrap();
        assert_eq!(
            read,
            ("B Question { tiles: [1, 2, 3] }".to_string(), (0xab, l))
        );
        let whole = "q\t00000000000000ab\ta=1.0 b=2.0";
        assert!(decode(whole).is_some());
        for bad in [
            "",
            "q",
            "q\t00000000000000ab",
            "q\t00000000000000ab\t",
            "q\tab\ta=1.0",
            "q\t00000000000000ab\ta=1.0 b",
            "q\t00000000000000ab\ta=1.0 b=",
            "q\t00000000000000ab\ta=1.0 =2.0",
            "q\t00000000000000ab\ta=1.0 b=NaN",
            "q\t00000000000000ab\ta=1.0 b=0.0",
            "q\t00000000000000ab\ta=1.0 b=-2.0",
            "q\t00000000000000ab\ta=1.0\tb=2.0",
        ] {
            assert_eq!(decode(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_search_keeps_its_fastest_and_the_best_of_each_kind() {
        // Kind: the tens digit. The fastest five are all of kind 1; 30 is the one of kind 3.
        let timed = [
            (21, 9.0),
            (10, 5.0),
            (11, 1.0),
            (12, 2.0),
            (22, 8.0),
            (13, 3.0),
            (30, 99.0),
            (14, 4.0),
            (15, 6.0),
        ];
        let kept: Vec<i32> = best(&timed, |c| c / 10).iter().map(|t| t.0).collect();
        assert_eq!(kept, [11, 12, 13, 14, 10, 22, 30]);
        assert_eq!(best(&timed[..2], |c| c / 10), [(10, 5.0), (21, 9.0)]);
    }

    #[test]
    fn a_list_holds_only_where_every_candidate_takes_the_time_it_did() {
        let was = [("a", 100.0), ("b", 200.0)];
        assert!(holds(&was, &[("b", 219.0), ("c", 1.0), ("a", 91.0)]));
        // Faster or slower than it was, either says the code changed; so does one not timed.
        assert!(!holds(&was, &[("a", 100.0), ("b", 221.0)]));
        assert!(!holds(&was, &[("a", 89.0), ("b", 200.0)]));
        assert!(!holds(&was, &[("a", 100.0)]));
    }

    #[test]
    fn a_search_among_other_candidates_is_another() {
        let of = |c: &[&str]| among(c.iter().map(ToString::to_string));
        assert_eq!(of(&["a", "b"]), of(&["a", "b"]));
        assert_ne!(of(&["a", "b"]), of(&["b", "a"]));
        assert_ne!(of(&["a", "b"]), of(&["a"]));
        assert_ne!(of(&["ab"]), of(&["a", "b"]));
    }
}
