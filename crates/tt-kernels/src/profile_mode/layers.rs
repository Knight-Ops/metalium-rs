//! A run of a few layers, scaled to the whole model. A profile of four layers says little of forty
//! until the ops that run once a layer are told from those that run once a chunk: taken together,
//! the second kind is overstated tenfold. Only the model knows which is which, and says so by
//! opening a layer's section (`burn_tt::profile::layer`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{traffic::full_speed_ms, ProfileReport, TraceSamples};

/// The name of the section of one layer of `kind`, of which this run has `here` and the whole model
/// `of`.
pub fn name(kind: &str, here: usize, of: usize) -> String {
    format!("{kind}[{here}/{of}]")
}

/// A section's layer: its kind, how many of them this run has and how many the whole model. `None`
/// where the section lies in no layer: the op runs once a replay, however many layers there are.
pub fn of(section: &str) -> Option<(&str, usize, usize)> {
    let outer = section.split('.').next()?;
    let (kind, n) = outer.strip_suffix(']')?.split_once('[')?;
    let (here, of) = n.split_once('/')?;
    let (here, of) = (here.parse().ok()?, of.parse().ok()?);
    (here > 0).then_some((kind, here, of))
}

/// How many times over the whole model runs an op of `section`, for each time this run does.
pub fn times(section: &str) -> f64 {
    of(section).map_or(1.0, |(_, here, of)| of as f64 / here as f64)
}

impl ProfileReport {
    /// The trace's time and traffic by kind of layer, here and in the whole model. Nothing where no
    /// op names its layer.
    pub(super) fn layers_table(&self, out: &mut String, t: &TraceSamples) {
        if t.ops.iter().all(|o| of(o.section).is_none()) {
            return;
        }
        #[derive(Default)]
        struct Row {
            layers: Option<(usize, usize)>,
            ops: u64,
            timed: u64,
            us: f64,
            bytes: u64,
        }
        let mut rows: BTreeMap<&str, Row> = BTreeMap::new();
        for (o, b) in t.ops.iter().zip(t.breakdowns()) {
            let layer = of(o.section);
            let r = rows
                .entry(layer.map_or("once a replay", |(kind, ..)| kind))
                .or_default();
            r.layers = layer.map(|(_, here, of)| (here, of));
            r.ops += 1;
            r.bytes += o.bytes.read + o.bytes.write;
            if let Some(b) = b {
                r.timed += 1;
                r.us += self.us(b.span);
            }
        }
        let _ = writeln!(
            out,
            "\nScaled to the whole model: an op inside a layer runs once for each of them, any other once \
             a replay. Time is of the ops that were timed, so it is low where some were not. Ops joined \
             across a layer's edge are the first's. All of it is one card's: cards that share the layers \
             share the time, and each chunk still waits for every card in turn.\n\n\
             | layer | here | whole model | ops | timed | ms here | **ms, whole model** | traffic at full \
             speed, ms here | **whole model** |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        let mut all = [0.0; 4];
        for (kind, r) in &rows {
            let (here, whole) = r.layers.unwrap_or((1, 1));
            let times = whole as f64 / here as f64;
            let (ms, moved) = (r.us / 1e3, full_speed_ms(r.bytes));
            let row = [ms, ms * times, moved, moved * times];
            for (a, x) in all.iter_mut().zip(row) {
                *a += x;
            }
            let [a, b, c, d] = row;
            let _ = writeln!(
                out,
                "| {kind} | {here} | {whole} | {} | {} | {a:.1} | {b:.1} | {c:.1} | {d:.1} |",
                r.ops, r.timed
            );
        }
        let [a, b, c, d] = all;
        let _ = writeln!(
            out,
            "| all | | | {} | {} | {a:.1} | {b:.1} | {c:.1} | {d:.1} |",
            t.ops.len(),
            rows.values().map(|r| r.timed).sum::<u64>()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    #[test]
    fn a_layers_name_says_how_many_there_are() {
        let n = name("attention", 1, 10);
        assert_eq!(of(&n), Some(("attention", 1, 10)));
        assert_eq!(of(&format!("{n}.attn.in")), Some(("attention", 1, 10)));
        assert_eq!(times(&format!("{n}.attn.in")), 10.0);
        for other in ["", "attn.in", "ple", "a[b/c]", "a[0/4]"] {
            assert_eq!((of(other), times(other)), (None, 1.0), "{other}");
        }
    }

    /// Work done once a replay is not multiplied with the layers.
    #[test]
    fn only_a_layers_ops_are_scaled() {
        let op = |section, read| OpInfo {
            section,
            bytes: OpBytes {
                read,
                ..OpBytes::default()
            },
            ..OpInfo::default()
        };
        let t = TraceSamples {
            ops: vec![
                op("linear[3/30].deltanet.in", 1_536_000_000),
                op("", 512_000_000),
            ],
            samples: vec![Vec::new(), Vec::new()],
            ..TraceSamples::default()
        };
        let mut out = String::new();
        ProfileReport::default().layers_table(&mut out, &t);
        assert!(
            out.contains("| linear | 3 | 30 | 1 | 0 | 0.0 | 0.0 | 3.0 | 30.0 |"),
            "{out}"
        );
        assert!(
            out.contains("| once a replay | 1 | 1 | 1 | 0 | 0.0 | 0.0 | 1.0 | 1.0 |"),
            "{out}"
        );
        assert!(
            out.contains("| all | | | 2 | 0 | 0.0 | 0.0 | 4.0 | 31.0 |"),
            "{out}"
        );
    }
}
