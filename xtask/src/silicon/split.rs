//! `--split`: a selection over both cards at once, its tests of one card first and those that open both after them.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use super::lock::two_card;
use super::long::LONG;
use super::{card0_only, Finished, Run};
use crate::testrun::pool::slowest_first;
use crate::testrun::{Selected, Verdict};

/// The cards a split run uses.
pub(super) const CARDS: [u16; 2] = [0, 1];

/// A selection by where its tests may run.
pub(super) struct Dealt {
    /// On card 0, whatever they are told: Burn's own.
    card0: Vec<Selected>,
    /// On the card that is free first, the longest first.
    either: Vec<Selected>,
    /// They open both cards, so nothing runs beside them. In the selection's order.
    both: Vec<Selected>,
}

impl Dealt {
    /// Deal `selection`, ordered by the `times` of its tests; one without is taken for as long as [`LONG`] allows it.
    pub(super) fn of(selection: &[Selected], times: &BTreeMap<String, f64>) -> Self {
        let mut known: BTreeMap<String, f64> = LONG
            .iter()
            .map(|&(test, secs)| (test.to_string(), secs as f64))
            .collect();
        known.extend(times.iter().map(|(test, secs)| (test.clone(), *secs)));
        let mut dealt = Dealt {
            card0: Vec::new(),
            either: Vec::new(),
            both: Vec::new(),
        };
        for s in selection {
            // Burn's own are named for what they test (`meshgrid`), so their names say nothing of cards.
            let to = if card0_only(&s.bin) {
                &mut dealt.card0
            } else if two_card(&s.full) {
                &mut dealt.both
            } else {
                &mut dealt.either
            };
            to.push(s.clone());
        }
        let order = slowest_first(&dealt.either, &known);
        dealt.either = order.iter().map(|&i| dealt.either[i].clone()).collect();
        dealt
    }

    /// Where each test runs, a line a test.
    pub(super) fn listing(&self) -> String {
        let of = |at: &str, tests: &[Selected]| -> String {
            let lines = tests.iter().map(|s| format!("{at:<12} {}\n", s.full));
            lines.collect()
        };
        of("card 0", &self.card0) + &of("either card", &self.either) + &of("both cards", &self.both)
    }

    /// Run the tests of one card on both at once, then the others. Each process of the first part holds the lock of its own
    /// card alone (`TT_LOCK_CARD`), so that the driver's binding refuses it the other one (`tt_kmd::Kmd::open`). A failure
    /// ends the run, once the other card's test has ended, unless the run goes on after failures.
    pub(super) fn run(&self, run: &Run<'_>) -> Result<Vec<Finished>, String> {
        let results = Mutex::new(Vec::new());
        let stopped = Mutex::new(None);
        let next = AtomicUsize::new(0);
        let is_stopped = || {
            stopped
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some()
        };
        let on = |card: u16, s: &Selected| {
            let held = card.to_string();
            let why = match run.test(card, s, &[("TT_LOCK_CARD", held)]) {
                Ok(f) => {
                    let failed = f.verdict != Verdict::Pass;
                    let mut results = results
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    results.push(f);
                    (failed && !run.o.keep_going).then_some(Ok(()))
                }
                Err(e) => Some(Err(e)),
            };
            if let Some(why) = why {
                let mut stopped = stopped
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                stopped.get_or_insert(why);
            }
        };
        std::thread::scope(|scope| {
            for card in CARDS {
                let (on, is_stopped, next) = (&on, &is_stopped, &next);
                scope.spawn(move || {
                    let own = self.card0.iter().filter(|_| card == 0);
                    let shared =
                        std::iter::from_fn(|| self.either.get(next.fetch_add(1, Ordering::SeqCst)));
                    for s in own.chain(shared) {
                        on(card, s);
                        if is_stopped() {
                            return;
                        }
                    }
                });
            }
        });
        let mut results = results
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match stopped
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some(Err(e)) => return Err(e),
            Some(Ok(())) => {}
            None => results.extend(run.in_turn(&[0], &self.both)?),
        }
        Ok(results)
    }
}
