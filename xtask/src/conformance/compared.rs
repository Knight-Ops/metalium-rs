//! A run held against the expected-failures list: what does not match, and the list that would.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use super::expected::{outcome, Group, Outcome};
use crate::testrun::pool::Ran;
use crate::testrun::Built;

pub(super) struct Compared<'a> {
    /// Each listed test's group.
    listed: BTreeMap<&'a str, &'a Group>,
    /// Each test that was run, with what its verdict means against the list.
    ran: Vec<(&'a Ran, Outcome)>,
    /// The listed tests that are gone: their binary was built and does not have them.
    stale: Vec<&'a str>,
}

impl<'a> Compared<'a> {
    /// `every`: all tests of `binaries`, those a filter left out among them.
    pub(super) fn of(
        groups: &'a [Group],
        ran: &'a [Ran],
        binaries: &[Built],
        every: &BTreeSet<String>,
    ) -> Self {
        let listed: BTreeMap<&str, &Group> = groups
            .iter()
            .flat_map(|g| g.tests.iter().map(move |t| (t.as_str(), g)))
            .collect();
        let of = |r: &Ran| {
            let group = listed.get(r.full.as_str());
            outcome(r.verdict, group.map(|g| g.category.as_str()))
        };
        let built = |test: &str| {
            let bin = test.split("::").next();
            binaries.iter().any(|b| Some(b.name.as_str()) == bin)
        };
        Compared {
            ran: ran.iter().map(|r| (r, of(r))).collect(),
            stale: listed
                .keys()
                .copied()
                .filter(|t| built(t) && !every.contains(*t))
                .collect(),
            listed,
        }
    }

    /// The tests whose outcome was `want`.
    fn with(&self, want: Outcome) -> impl Iterator<Item = &'a Ran> + '_ {
        self.ran
            .iter()
            .filter(move |(_, o)| *o == want)
            .map(|(r, _)| *r)
    }

    fn count(&self, want: Outcome) -> usize {
        self.with(want).count()
    }

    fn untriaged(&self) -> usize {
        self.listed
            .values()
            .filter(|g| g.category == "todo")
            .count()
    }

    /// Whether the list says what the run found, with a reason for each failure.
    pub(super) fn matches(&self) -> bool {
        self.count(Outcome::UnexpectedFailure) == 0
            && self.count(Outcome::UnexpectedPass) == 0
            && self.stale.is_empty()
            && self.untriaged() == 0
    }

    /// The counts, then a line on everything that does not match.
    pub(super) fn summary(&self, elapsed: Duration) -> String {
        let mut s = format!(
            "\n{} run in {:.0}s: {} passed, {} failed as expected, {} unexpected failures, {} unexpected passes\n",
            self.ran.len(),
            elapsed.as_secs_f64(),
            self.count(Outcome::Pass),
            self.count(Outcome::ExpectedFailure),
            self.count(Outcome::UnexpectedFailure),
            self.count(Outcome::UnexpectedPass),
        );
        let mut by_category: BTreeMap<&str, usize> = BTreeMap::new();
        for r in self.with(Outcome::ExpectedFailure) {
            *by_category
                .entry(&self.listed[r.full.as_str()].category)
                .or_default() += 1;
        }
        for (c, n) in &by_category {
            s += &format!("  expected failures, {c}: {n}\n");
        }
        for (r, outcome) in &self.ran {
            match outcome {
                Outcome::UnexpectedFailure => {
                    s += &format!(
                        "UNEXPECTED {} {}\n    output: {}\n",
                        r.verdict,
                        r.full,
                        r.out.display()
                    );
                }
                Outcome::UnexpectedPass => {
                    s += &format!(
                        "UNEXPECTED PASS {} (listed as: {}); remove it from the expected-failures file\n",
                        r.full,
                        self.listed[r.full.as_str()].reason
                    );
                }
                Outcome::Pass | Outcome::ExpectedFailure => {}
            }
        }
        for t in &self.stale {
            s += &format!("STALE ENTRY {t}: no such test any more\n");
        }
        match self.untriaged() {
            0 => {}
            n => {
                s += &format!(
                    "{n} untriaged entries (category `todo`): give each a category and a reason\n"
                );
            }
        }
        s
    }

    /// `groups` without the entries that passed or are gone, and with the new failures under `todo`.
    pub(super) fn updated(&self, groups: &[Group]) -> Vec<Group> {
        let mut groups = groups.to_vec();
        let passed: BTreeSet<&str> = self
            .with(Outcome::UnexpectedPass)
            .map(|r| r.full.as_str())
            .collect();
        for g in &mut groups {
            g.tests
                .retain(|t| !passed.contains(t.as_str()) && !self.stale.contains(&t.as_str()));
        }
        let new: BTreeSet<String> = self
            .with(Outcome::UnexpectedFailure)
            // A `slow` test that failed stays in its group, for a person to look at.
            .filter(|r| !self.listed.contains_key(r.full.as_str()))
            .map(|r| r.full.clone())
            .collect();
        if !new.is_empty() {
            match groups.iter_mut().find(|g| g.category == "todo") {
                Some(g) => g.tests.extend(new),
                None => groups.push(Group {
                    category: "todo".into(),
                    reason: "TODO: not triaged yet".into(),
                    timeout_secs: None,
                    tests: new,
                }),
            }
        }
        groups
    }
}
