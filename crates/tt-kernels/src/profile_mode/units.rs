//! Whether an op keeps the whole chip working or the chip waits for a few of its units: how many
//! units' worth of work its units did, where the rest of their time went, and whether the slowest
//! had more to do or were slower at the same.

use std::fmt::Write as _;

use super::{named, OpInfo, ProfileReport, TraceSamples, UnitMedian};

/// Why an op's slowest units took longer than the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// They did not: no unit took a tenth longer than the mean.
    Even,
    Entries,
    Bytes,
    Both,
    /// As much to do as the others, and slower at it.
    Neither,
}

impl Cause {
    pub const ALL: [Cause; 5] = [
        Cause::Even,
        Cause::Entries,
        Cause::Bytes,
        Cause::Both,
        Cause::Neither,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Cause::Even => "even",
            Cause::Entries => "more entries",
            Cause::Bytes => "more bytes",
            Cause::Both => "more entries and bytes",
            Cause::Neither => "neither",
        }
    }
}

/// How one op used the chip. Times are in tile cycles, summed over units where named so.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Use {
    /// The op's span on unit 0, and the trace's units: `span * units` is the time there was.
    pub span: u64,
    pub units: u32,
    /// Units that had work in it.
    pub used: u32,
    /// The units' work over the slowest unit's: how many units as busy as the slowest would do it.
    pub effective: f64,
    /// Of the time there was, what no unit worked: in all, and of it what waited for the other card,
    /// what units the op gave nothing lost, and what units that finished early lost. The three add
    /// up to the first.
    pub idle: f64,
    pub other_card: f64,
    pub unused: f64,
    pub uneven: f64,
    pub cause: Cause,
}

/// A unit's work counts as longer than the mean from a tenth over it; below, a cause would be read
/// off the noise of one replay.
const LONGER: f64 = 0.1;

/// The share of the slowest units' extra time that their extra entries (or bytes) must match to be
/// named its cause: half, so that a cause explains more of it than it leaves.
const EXPLAINS: f64 = 0.5;

impl Use {
    /// From op `o`'s units, each one's median work, and its span. `None` without a unit's time.
    pub fn of(o: &OpInfo, units: &[UnitMedian], span: u64) -> Option<Use> {
        let slowest = units.iter().map(|u| u.work).max().filter(|&w| w > 0)?;
        let n = (o.load.units as usize).max(units.len());
        let total: u64 = units.iter().map(|u| u.work).sum();
        let effective = total as f64 / slowest as f64;
        let there = span as f64 * n as f64;
        let idle = span as f64 * (n as f64 - effective);
        let used = o.units.clamp(1, n);
        let (other_card, unused) = if o.other_card {
            (idle, 0.0)
        } else {
            // The units given nothing can have lost no more than was lost.
            (0.0, (there * (n - used) as f64 / n as f64).min(idle))
        };
        Some(Use {
            span,
            units: n as u32,
            used: used as u32,
            effective,
            idle,
            other_card,
            unused,
            uneven: idle - other_card - unused,
            cause: cause(o, units, used),
        })
    }
}

/// What the slowest units had more of than the mean of the `used` units that worked. The slowest are
/// those nearer the slowest than the mean.
fn cause(o: &OpInfo, units: &[UnitMedian], used: usize) -> Cause {
    // Units without work arrive at the barrier at once: the `used` busiest are those that worked.
    let mut by: Vec<&UnitMedian> = units.iter().collect();
    by.sort_by_key(|u| std::cmp::Reverse(u.work));
    by.truncate(used);
    let mean = |v: &[&UnitMedian], f: &dyn Fn(&UnitMedian) -> f64| {
        v.iter().map(|u| f(u)).sum::<f64>() / v.len().max(1) as f64
    };
    let work = |u: &UnitMedian| u.work as f64;
    let all = mean(&by, &work);
    let slowest = by.first().map_or(0.0, |u| work(u));
    if slowest < all * (1.0 + LONGER) {
        return Cause::Even;
    }
    let slow: Vec<&UnitMedian> = by
        .iter()
        .copied()
        .filter(|u| work(u) >= (all + slowest) / 2.0)
        .collect();
    let more = |f: &dyn Fn(&UnitMedian) -> f64| {
        let of_all = mean(&by, f);
        if of_all > 0.0 {
            mean(&slow, f) / of_all - 1.0
        } else {
            0.0
        }
    };
    let longer = more(&work) * EXPLAINS;
    let entries = more(&|u| o.unit_bytes(u.unit).map_or(0.0, |b| b.listed as f64)) >= longer;
    let bytes = more(&|u| {
        o.unit_bytes(u.unit)
            .map_or(0.0, |b| (b.read + b.write + b.l1 - b.ahead) as f64)
    }) >= longer;
    match (entries, bytes) {
        (true, true) => Cause::Both,
        (true, false) => Cause::Entries,
        (false, true) => Cause::Bytes,
        (false, false) => Cause::Neither,
    }
}

impl TraceSamples {
    /// Each op's [`Use`], `None` where no replay stamped it.
    pub fn uses(&self) -> Vec<Option<Use>> {
        self.ops
            .iter()
            .zip(self.unit_medians())
            .zip(self.medians())
            .map(|((o, units), m)| Use::of(o, &units, m?.span))
            .collect()
    }
}

impl ProfileReport {
    /// Is the whole chip working, or waiting for a few units: over the trace, by cause, and the ops
    /// that lose the most.
    pub(super) fn units_table(&self, out: &mut String, t: &TraceSamples, wall_us: Option<f64>) {
        let uses = t.uses();
        let known: Vec<(usize, &Use)> = uses
            .iter()
            .enumerate()
            .filter_map(|(i, u)| Some((i, u.as_ref()?)))
            .collect();
        let sum = |f: &dyn Fn(&Use) -> f64| known.iter().map(|(_, u)| f(u)).sum::<f64>();
        let there = sum(&|u| u.span as f64 * f64::from(u.units));
        if there == 0.0 {
            return;
        }
        let span = sum(&|u| u.span as f64);
        let pct = |x: f64| 100.0 * x / there;
        let wall = wall_us.filter(|w| *w > 0.0).map_or(String::new(), |w| {
            format!(
                ", {:.0}% of a replay's {w:.1} us",
                100.0 * self.us(span as u64) / w
            )
        });
        let _ = writeln!(
            out,
            "\nIs the whole chip working? Of the time the units had in the ops that were timed, {:.1}% \
             was idle: the chip did the work of {:.1} units out of {}. These shares are of the time \
             covered: {} of {} ops, {:.1} us{wall}.\n\n\
             | the units' time | % |\n|---|--:|\n| working | {:.1} |\n\
             | waiting for the other card | {:.1} |\n\
             | idle, the op gave them nothing | {:.1} |\n\
             | idle, done before the slowest unit | {:.1} |",
            pct(sum(&|u| u.idle)),
            (there - sum(&|u| u.idle)) / span,
            known.iter().map(|(_, u)| u.units).max().unwrap_or(0),
            known.len(),
            t.ops.len(),
            self.us(span as u64),
            pct(there - sum(&|u| u.idle)),
            pct(sum(&|u| u.other_card)),
            pct(sum(&|u| u.unused)),
            pct(sum(&|u| u.uneven)),
        );
        let _ = writeln!(
            out,
            "\nWhat the slowest units had more of than the mean, over the last of these. `neither`: as \
             much to do, and slower at it.\n\n| cause | ops | % of the units' time |\n|---|--:|--:|"
        );
        for c in Cause::ALL {
            let of = |u: &Use| u.cause == c && u.other_card == 0.0;
            let ops = known.iter().filter(|(_, u)| of(u)).count();
            if ops > 0 {
                let lost = sum(&|u| if of(u) { u.uneven } else { 0.0 });
                let _ = writeln!(out, "| {} | {ops} | {:.1} |", c.name(), pct(lost));
            }
        }
        let mut by = known.clone();
        by.sort_by(|a, b| b.1.idle.total_cmp(&a.1.idle));
        let _ = writeln!(
            out,
            "\n| op | label | what | span us | units with work | worth units | idle % | of all idle % \
             | replays | the slowest had |\n|--:|---|---|--:|--:|--:|--:|--:|--:|---|"
        );
        let idle = sum(&|u| u.idle).max(1.0);
        for (i, u) in by.into_iter().take(25) {
            let o = &t.ops[i];
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {:.1} | {} | {:.1} | {:.0} | {:.1} | {} | {} |",
                named(o.label),
                o.what,
                self.us(u.span),
                u.used,
                u.effective,
                100.0 * u.idle / (u.span as f64 * f64::from(u.units)).max(1.0),
                100.0 * u.idle / idle,
                t.samples[i].len(),
                if o.other_card {
                    "to wait for the other card"
                } else {
                    u.cause.name()
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    fn medians(work: &[u64]) -> Vec<UnitMedian> {
        work.iter()
            .enumerate()
            .map(|(u, &work)| UnitMedian {
                unit: u as u16,
                work,
                work_p10: work,
                work_p90: work,
                wait: 0,
                push: 0,
                drain: 0,
                words: 0,
                writer: 0,
                samples: 1,
            })
            .collect()
    }

    /// An op over `of` units whose unit `u` has `load[u]`: entries and bytes.
    fn op(of: u32, load: &[(u64, u64)]) -> OpInfo {
        OpInfo {
            units: load.iter().filter(|l| l.0 > 0).count(),
            unit_bytes: load
                .iter()
                .enumerate()
                .map(|(u, &(listed, read))| {
                    (
                        u as u16,
                        OpBytes {
                            listed,
                            read,
                            ..OpBytes::default()
                        },
                    )
                })
                .collect(),
            load: entries::Entries {
                units: of,
                ..Default::default()
            },
            ..OpInfo::default()
        }
    }

    /// Eight units of a hundred and twenty, all as busy: worth eight, the rest given nothing. The
    /// same work with one unit three times as long: the rest finish early.
    #[test]
    fn idle_time_is_split_by_what_the_units_waited_for() {
        let u = Use::of(&op(120, &[(10, 10); 8]), &medians(&[100; 8]), 100).unwrap();
        assert_eq!((u.effective, u.idle), (8.0, 11_200.0));
        assert_eq!((u.unused, u.uneven, u.other_card), (11_200.0, 0.0, 0.0));
        assert_eq!(u.cause, Cause::Even);
        let u = Use::of(&op(4, &[(10, 10); 4]), &medians(&[300, 100, 100, 100]), 300).unwrap();
        assert_eq!((u.effective, u.idle), (2.0, 600.0));
        assert_eq!((u.unused, u.uneven), (0.0, 600.0));
        // An exchange's one unit waits for the other card, and so does the chip: not imbalance.
        let mut exchange = op(120, &[(3, 0)]);
        exchange.other_card = true;
        let u = Use::of(&exchange, &medians(&[500]), 500).unwrap();
        assert_eq!(
            (u.other_card, u.unused, u.uneven),
            (500.0 * 119.0, 0.0, 0.0)
        );
        assert!(Use::of(&op(4, &[]), &[], 100).is_none());
    }

    /// The slowest unit has three times the entries, or the bytes, or both, or no more than the rest.
    #[test]
    fn the_slowest_units_are_set_against_what_they_had_to_do() {
        let of = |first: (u64, u64)| {
            let load = [first, (10, 10), (10, 10), (10, 10)];
            Use::of(&op(4, &load), &medians(&[300, 100, 100, 100]), 300)
                .unwrap()
                .cause
        };
        assert_eq!(of((30, 10)), Cause::Entries);
        assert_eq!(of((10, 30)), Cause::Bytes);
        assert_eq!(of((30, 30)), Cause::Both);
        assert_eq!(of((10, 10)), Cause::Neither);
        // A little more work does not explain three times the time.
        assert_eq!(of((12, 12)), Cause::Neither);
        let even = Use::of(
            &op(4, &[(30, 30), (10, 10), (10, 10), (10, 10)]),
            &medians(&[105, 100, 100, 100]),
            105,
        );
        assert_eq!(even.unwrap().cause, Cause::Even);
    }
}
