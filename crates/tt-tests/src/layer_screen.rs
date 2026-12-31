//! `TT_GEN_LAYERS=n`: a generation benchmark on a model's first `n` layers, in minutes where the
//! whole model takes half an hour, reported as ms a layer by kind.
//!
//! A whole prefill is `fixed + sum(layers of a kind x that kind's ms)`. One run of `n` layers
//! cannot tell those apart, so the benchmark runs the fewest prefixes of the model that can: for
//! Inkling 2 Mini's five sliding layers and a full one, 1, 5 and 6 layers. Each prefix is loaded,
//! captured and timed on its own, at the real cache length and chunk size.
//!
//! **A screen, never the final number.** A few layers' programs fit a unit's program cache where
//! the whole model's are paged in and out or refuse a capture, and their tensors leave room in L1
//! and GDDR that the whole model's do not. Use it to drop or keep a change; take the number from
//! the whole model.

/// The prefixes to run and what they took.
pub struct LayerScreen {
    /// Each layer's kind, for the layers that may be run as a prefix.
    kinds: Vec<&'static str>,
    /// The whole model's layer visits by kind.
    whole: Vec<(&'static str, usize)>,
    prefixes: Vec<usize>,
    on: bool,
    /// `(what, layers, ms)`.
    times: Vec<(String, usize, f64)>,
}

/// What the prefixes' times solve to: the ms no layer accounts for, and a layer's by kind.
#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    pub fixed: f64,
    pub kinds: Vec<(&'static str, f64)>,
}

impl LayerScreen {
    /// `TT_GEN_LAYERS`'s screen of a model whose first layers are `kinds` and whose whole run
    /// visits `whole`; unset, one run of `otherwise` layers and no split.
    pub fn from_env(
        kinds: Vec<&'static str>,
        whole: Vec<(&'static str, usize)>,
        otherwise: usize,
    ) -> Self {
        let n = std::env::var("TT_GEN_LAYERS").ok().map(|v| {
            v.trim()
                .parse()
                .unwrap_or_else(|e| panic!("TT_GEN_LAYERS={v}: {e}"))
        });
        Self::new(kinds, whole, n, otherwise)
    }

    fn new(
        kinds: Vec<&'static str>,
        whole: Vec<(&'static str, usize)>,
        n: Option<usize>,
        otherwise: usize,
    ) -> Self {
        if let Some(n) = n {
            assert!(
                (1..=kinds.len()).contains(&n),
                "TT_GEN_LAYERS={n}: this model runs as its first 1 to {} layers",
                kinds.len()
            );
        }
        Self {
            prefixes: n.map_or_else(|| vec![otherwise], |n| prefixes(&kinds[..n])),
            on: n.is_some(),
            kinds,
            whole,
            times: Vec::new(),
        }
    }

    /// The layer counts to load, capture and time, ascending.
    pub fn prefixes(&self) -> Vec<usize> {
        self.prefixes.clone()
    }

    /// What a row's name says of a run of `layers` layers: nothing where this is no screen.
    pub fn suffix(&self, layers: usize) -> String {
        match self.on {
            true => format!(", first {layers} layers (a screen)"),
            false => String::new(),
        }
    }

    /// `what` (the same words at every prefix) took `ms` on the first `layers` layers.
    pub fn took(&mut self, what: &str, layers: usize, ms: f64) {
        self.times.push((what.into(), layers, ms));
    }

    /// Each `what`'s [`Split`], in the order first timed; `None` where its prefixes do not tell
    /// the kinds apart (a screen of one layer).
    pub fn splits(&self) -> Vec<(String, Option<Split>)> {
        let mut whats: Vec<&String> = Vec::new();
        for (w, ..) in &self.times {
            if !whats.contains(&w) {
                whats.push(w);
            }
        }
        whats
            .into_iter()
            .map(|what| {
                let times: Vec<(usize, f64)> = self
                    .times
                    .iter()
                    .filter(|(w, ..)| w == what)
                    .map(|&(_, n, ms)| (n, ms))
                    .collect();
                (what.clone(), split(&self.kinds, &times))
            })
            .collect()
    }

    /// The whole model's ms by `s`; `None` if it has layers of a kind the screen did not run.
    pub fn whole(&self, s: &Split) -> Option<f64> {
        self.whole.iter().try_fold(s.fixed, |sum, (kind, visits)| {
            let (_, ms) = s.kinds.iter().find(|(k, _)| k == kind)?;
            Some(sum + *visits as f64 * ms)
        })
    }

    /// Print and record every split, with the whole model's time they add up to. Nothing where
    /// this is no screen.
    pub fn report(&self, name: &str) {
        if !self.on {
            return;
        }
        eprintln!(
            "TT_GEN_LAYERS: prefixes of {:?} layers. A screen: these programs fit the program cache \
             where the whole model's may not, so the final number is the whole model's.",
            self.prefixes
        );
        let row = |key: String, ms: f64| {
            crate::bench::report(&key, "ms", "derived", crate::bench::Stats::of([ms]));
        };
        for (what, split) in self.splits() {
            let Some(s) = split else {
                eprintln!("{what}: one prefix does not tell a layer from the rest");
                continue;
            };
            for (kind, ms) in &s.kinds {
                row(format!("{name}, {what}, a {kind} layer (a screen)"), *ms);
            }
            row(
                format!("{name}, {what}, outside the layers (a screen)"),
                s.fixed,
            );
            match self.whole(&s) {
                Some(ms) => row(
                    format!("{name}, {what}, the whole model's layers at these (a screen)"),
                    ms,
                ),
                None => {
                    eprintln!("{what}: the whole model has kinds of layer this screen did not run");
                }
            }
        }
    }
}

fn distinct(kinds: &[&'static str]) -> Vec<&'static str> {
    let mut out = Vec::new();
    for &k in kinds {
        if !out.contains(&k) {
            out.push(k);
        }
    }
    out
}

/// The equation a prefix of `n` layers gives: one for the fixed part, then its layers of each kind.
fn equation(kinds: &[&'static str], of: &[&'static str], n: usize) -> Vec<f64> {
    std::iter::once(1.0)
        .chain(
            of.iter()
                .map(|k| kinds[..n].iter().filter(|l| *l == k).count() as f64),
        )
        .collect()
}

/// The fewest prefixes of `kinds`, all of it among them, whose times tell every kind's layers
/// apart: the shortest ends of runs of one kind that each add something new, so two prefixes that
/// differ in one kind differ in as many of its layers as they can.
fn prefixes(kinds: &[&'static str]) -> Vec<usize> {
    let of = distinct(kinds);
    let n = kinds.len();
    let ends = (1..n).filter(|&i| i == 1 || kinds[i - 1] != kinds[i]);
    // Where the runs' ends do not suffice, any prefix may.
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut out = Vec::new();
    for i in std::iter::once(n).chain(ends).chain(1..n) {
        rows.push(equation(kinds, &of, i));
        if rank(&rows) == rows.len() {
            out.push(i);
        } else {
            rows.pop();
        }
    }
    out.sort_unstable();
    out
}

/// Row echelon form by partial pivoting, over the first `cols` columns: the pivots found.
fn eliminate(rows: &mut [Vec<f64>], cols: usize) -> usize {
    let mut at = 0;
    for c in 0..cols {
        let Some(p) =
            (at..rows.len()).max_by(|&a, &b| rows[a][c].abs().total_cmp(&rows[b][c].abs()))
        else {
            break;
        };
        // Counts of layers, small integers: what elimination leaves of a zero is far below this.
        if rows[p][c].abs() < 1e-9 {
            continue;
        }
        rows.swap(at, p);
        let pivot = rows[at].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != at {
                let by = row[c] / pivot[c];
                row.iter_mut().zip(&pivot).for_each(|(x, p)| *x -= by * p);
            }
        }
        at += 1;
    }
    at
}

fn rank(rows: &[Vec<f64>]) -> usize {
    eliminate(&mut rows.to_vec(), rows[0].len())
}

/// The fixed part and each kind's ms that `times`, one a prefix of `kinds`, solve to.
fn split(kinds: &[&'static str], times: &[(usize, f64)]) -> Option<Split> {
    let longest = times.iter().map(|t| t.0).max()?;
    let of = distinct(&kinds[..longest]);
    let unknowns = of.len() + 1;
    let mut rows: Vec<Vec<f64>> = times
        .iter()
        .map(|&(n, ms)| {
            let mut row = equation(kinds, &of, n);
            row.push(ms);
            row
        })
        .collect();
    if rows.len() != unknowns || eliminate(&mut rows, unknowns) != unknowns {
        return None;
    }
    let x: Vec<f64> = (0..unknowns)
        .map(|i| rows[i][unknowns] / rows[i][i])
        .collect();
    Some(Split {
        fixed: x[0],
        kinds: of.into_iter().zip(x[1..].iter().copied()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const INKLING: [&str; 6] = ["s", "s", "s", "s", "s", "f"];
    const QWEN4: [&str; 4] = ["d", "n", "d", "f"];

    #[test]
    fn the_fewest_prefixes_that_tell_the_kinds_apart() {
        assert_eq!(prefixes(&INKLING), [1, 5, 6]);
        assert_eq!(prefixes(&QWEN4), [1, 2, 3, 4]);
        assert_eq!(prefixes(&["a"; 4]), [1, 4]);
        assert_eq!(prefixes(&["a"]), [1]);
        // A run's ends alone do not separate these two kinds from the fixed part.
        assert_eq!(prefixes(&["a", "b"]), [1, 2]);
        // Eight of Qwen4's layers need no more runs than its four.
        let eight = ["d", "n", "d", "f", "d", "d", "d", "f"];
        assert_eq!(prefixes(&eight).len(), 4);
        assert_eq!(prefixes(&eight).last(), Some(&8));
    }

    #[test]
    fn the_times_solve_to_the_costs_they_were_made_of() {
        for (kinds, cost) in [
            (&INKLING[..], vec![("s", 20.0), ("f", 35.0)]),
            (&QWEN4[..], vec![("d", 7.0), ("n", 11.0), ("f", 3.0)]),
        ] {
            let whole: Vec<(&'static str, usize)> = cost.iter().map(|&(k, _)| (k, 8)).collect();
            let mut s = LayerScreen::new(kinds.to_vec(), whole, Some(kinds.len()), 0);
            for n in s.prefixes() {
                let layers: f64 = kinds[..n]
                    .iter()
                    .map(|k| cost.iter().find(|c| c.0 == *k).unwrap().1)
                    .sum();
                s.took("prefill", n, 100.0 + layers);
            }
            let (_, got) = s.splits().remove(0);
            let got = got.unwrap();
            // Whole numbers through a few eliminations of small integers.
            assert!((got.fixed - 100.0).abs() < 1e-9, "{got:?}");
            for ((k, ms), (want_k, want)) in got.kinds.iter().zip(&cost) {
                assert!(k == want_k && (ms - want).abs() < 1e-9, "{got:?}");
            }
            let want = 100.0 + 8.0 * cost.iter().map(|c| c.1).sum::<f64>();
            assert!((s.whole(&got).unwrap() - want).abs() < 1e-9);
        }
    }

    #[test]
    fn what_a_screen_cannot_tell_it_does_not_say() {
        // One layer: no split.
        let mut one = LayerScreen::new(INKLING.to_vec(), vec![("s", 40), ("f", 8)], Some(1), 0);
        one.took("prefill", 1, 10.0);
        assert_eq!(one.splits(), [("prefill".to_string(), None)]);
        // Sliding layers alone: a split, but no whole model.
        let mut slid = LayerScreen::new(INKLING.to_vec(), vec![("s", 40), ("f", 8)], Some(5), 0);
        assert_eq!(slid.prefixes(), [1, 5]);
        slid.took("prefill", 1, 10.0);
        slid.took("prefill", 5, 30.0);
        let s = slid.splits().remove(0).1.unwrap();
        assert_eq!(s.kinds, [("s", 5.0)]);
        assert_eq!(slid.whole(&s), None);
    }

    #[test]
    fn unset_it_is_one_run_named_as_before() {
        let s = LayerScreen::new(INKLING.to_vec(), vec![], None, 24);
        assert_eq!((s.prefixes(), s.suffix(24)), (vec![24], String::new()));
    }

    #[test]
    #[should_panic(expected = "its first 1 to 6 layers")]
    fn more_layers_than_run_as_a_prefix_are_refused() {
        LayerScreen::new(INKLING.to_vec(), vec![], Some(7), 24);
    }
}
