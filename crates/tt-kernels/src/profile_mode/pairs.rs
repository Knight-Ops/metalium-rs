//! Which op writes to GDDR what which other op reads back: the largest such pairs of a trace. Joining
//! a pair, or keeping the value in the units' own memory, saves the read and, where nobody else reads
//! it, the write.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::traffic::full_speed_ms;
use super::{layers, named, OpInfo, ProfileReport, TraceSamples};

/// An op whose values an op reads: its index in the trace, the bytes read of them once, and the
/// bytes read again. Rows an index on the card picks count as read once here; [`pairs`] corrects it.
pub type MadeBy = (u32, u64, u64);

/// One kind of pair: the writer's name, then the reader's ([`name`]).
pub type Kind = [String; 2];

/// An op's name in a pair: its section without the layer it lies in, so that the same part of every
/// kind of layer is one row, and its label, of a long joined op the first part and the last.
pub fn name(section: &str, label: &str) -> String {
    let part = match layers::of(section) {
        Some((kind, ..)) => section.split_once('.').map_or(kind, |(_, part)| part),
        None => section,
    };
    let parts: Vec<&str> = label.split(" + ").collect();
    let label = match parts[..] {
        [first, _, _, .., last] => format!("{first} + ... + {last} ({} parts)", parts.len()),
        _ => named(label).to_string(),
    };
    match part {
        "" => label,
        part => format!("{part}: {label}"),
    }
}

/// A kind's pairs over the trace: how many, the bytes read once and again, and both over the whole
/// model's layers ([`layers::times`] of the reader).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sum {
    pub pairs: u64,
    pub once: u64,
    pub again: u64,
    pub model: f64,
}

/// The pairs of `ops`, the most bytes read first.
pub fn pairs(ops: &[OpInfo]) -> Vec<(Kind, Sum)> {
    let mut by: BTreeMap<Kind, Sum> = BTreeMap::new();
    for reader in ops {
        for &(writer, once, again) in &reader.made_by {
            let Some(writer) = ops.get(writer as usize) else {
                continue;
            };
            let s = by
                .entry([
                    name(writer.section, writer.label),
                    name(reader.section, reader.label),
                ])
                .or_default();
            // What exceeds all the writer wrote was read before, wherever the index points.
            let most = match writer.bytes.write {
                0 => once,
                wrote => once.min(wrote),
            };
            s.pairs += 1;
            s.once += most;
            s.again += once - most + again;
            s.model += (once + again) as f64 * layers::times(reader.section);
        }
    }
    let mut out: Vec<_> = by.into_iter().collect();
    out.sort_by(|a, b| b.1.model.total_cmp(&a.1.model));
    out
}

impl ProfileReport {
    pub(super) fn pairs_table(&self, out: &mut String, t: &TraceSamples) {
        let all = pairs(&t.ops);
        if all.is_empty() {
            return;
        }
        let _ = writeln!(
            out,
            "\nWho reads back what who wrote, the largest first (counted, not measured). A value with \
             several readers is in several rows. What an index on the card may skip is counted as read, so \
             such a row is the most it can be.\n\n\
             | written by | read by | pairs | MB read | of it again | ms at full speed | whole model, ms \
             |\n|---|---|--:|--:|--:|--:|--:|"
        );
        for (kind, s) in all.iter().take(20) {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {:.1} | {:.1} | {:.2} | {:.1} |",
                kind[0],
                kind[1],
                s.pairs,
                (s.once + s.again) as f64 / 1e6,
                s.again as f64 / 1e6,
                full_speed_ms(s.once + s.again),
                full_speed_ms(s.model as u64),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    #[test]
    fn pairs_of_a_kind_are_summed_and_scaled_by_the_readers_layer() {
        let op = |section, label, made_by| OpInfo {
            section,
            label,
            made_by,
            ..OpInfo::default()
        };
        let ops = vec![
            op("a[2/20].in", "write", vec![]),
            op("a[2/20].in", "read", vec![(0, 100, 50)]),
            op("a[2/20].in", "write", vec![]),
            op("a[2/20].in", "read", vec![(2, 100, 0), (99, 7, 7)]),
            op("", "last", vec![(3, 400, 0)]),
        ];
        let p = pairs(&ops);
        // The short run's largest is the last op; the whole model's is the layers'.
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].0, ["in: write", "in: read"]);
        assert_eq!((p[0].1.pairs, p[0].1.once, p[0].1.again), (2, 200, 50));
        assert_eq!((p[0].1.model, p[1].1.model), (2500.0, 400.0));
        let t = TraceSamples {
            ops,
            ..TraceSamples::default()
        };
        let mut out = String::new();
        ProfileReport::default().pairs_table(&mut out, &t);
        assert!(out.contains("| in: write | in: read | 2 |"), "{out}");
    }

    /// Rows picked on the card from a small value are mostly read again. **Control:** a value as
    /// large as what is read of it is read once.
    #[test]
    fn no_more_is_read_once_than_was_written() {
        let again = |wrote| {
            let mut writer = OpInfo {
                label: "w",
                ..OpInfo::default()
            };
            writer.bytes.write = wrote;
            let reader = OpInfo {
                label: "r",
                made_by: vec![(0, 400, 5)],
                ..OpInfo::default()
            };
            let s = pairs(&[writer, reader])[0].1;
            (s.once, s.again)
        };
        assert_eq!(again(10), (10, 395));
        assert_eq!(again(400), (400, 5));
    }

    /// The same part of two kinds of layer is one row, each scaled by its own layers.
    #[test]
    fn a_part_is_one_row_over_all_kinds_of_layer() {
        let op = |section, made_by| OpInfo {
            section,
            label: "x",
            made_by,
            ..OpInfo::default()
        };
        let p = pairs(&[
            op("a[1/10].in", vec![]),
            op("a[1/10].in", vec![(0, 100, 0)]),
            op("b[3/6].in", vec![]),
            op("b[3/6].in", vec![(2, 100, 0)]),
        ]);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].1.pairs, p[0].1.model), (2, 1200.0));
        assert_eq!(name("a[1/10]", "x"), "a: x");
        assert_eq!(name("head", "x + y + z"), "head: x + y + z");
        assert_eq!(name("", "x + y + z + w"), "x + ... + w (4 parts)");
    }
}
