//! Ops that only move data and read it many times over. A product reads its rows again by design; a
//! repack, a select or a copy has no such reason, so each extra pass is time the model's code or
//! the op's routing can give back.

use std::fmt::Write as _;

use super::{named, OpInfo, ProfileReport, TraceSamples};

/// How many times over a move may read its source before the report warns.
pub const TIMES: f64 = 4.0;

/// Whether an op that launches `launches` kernels and reads `placed` bytes at known places,
/// `distinct` of them different, only moves data and reads it more than [`TIMES`] times over.
pub fn repeats(launches: u32, placed: u64, distinct: u64) -> bool {
    launches == 0 && distinct > 0 && placed as f64 > TIMES * distinct as f64
}

fn op_repeats(o: &OpInfo) -> bool {
    repeats(o.bytes.launches, o.bytes.placed()[0], o.distinct_read)
}

impl ProfileReport {
    /// The warning, the ops by what their extra passes read, and what could not be judged.
    pub(super) fn copies_table(&self, out: &mut String, t: &TraceSamples) {
        let mut rows: Vec<usize> = (0..t.ops.len())
            .filter(|&i| op_repeats(&t.ops[i]))
            .collect();
        let unknown = t
            .ops
            .iter()
            .filter(|o| o.bytes.launches == 0 && o.bytes.hidden.reads > 0)
            .count();
        if rows.is_empty() && unknown == 0 {
            return;
        }
        let extra = |i: usize| t.ops[i].bytes.placed()[0] - t.ops[i].distinct_read;
        rows.sort_by_key(|&i| std::cmp::Reverse(extra(i)));
        let spans: Vec<Option<f64>> = t
            .breakdowns()
            .iter()
            .map(|b| b.as_ref().map(|b| self.us(b.span)))
            .collect();
        if !rows.is_empty() {
            let us: f64 = rows.iter().filter_map(|&i| spans[i]).sum();
            let _ = writeln!(
                out,
                "\n**Warning: {} ops only move data and read it more than {TIMES:.0} times over, {:.1} MB \
                 more than they need; they took {:.2} ms.** Nothing in such a result needs a second \
                 read: look at the order of reshapes and swaps in the model's code, and at padding.\n\n\
                 | op | label | what | section | us | read MB | distinct MB | times over |\n\
                 |--:|---|---|---|--:|--:|--:|--:|",
                rows.len(),
                rows.iter().map(|&i| extra(i)).sum::<u64>() as f64 / 1e6,
                us / 1e3,
            );
            for &i in rows.iter().take(20) {
                let o = &t.ops[i];
                let placed = o.bytes.placed()[0];
                let _ = writeln!(
                    out,
                    "| {i} | {} | {} | {} | {} | {:.2} | {:.2} | {:.1} |",
                    o.label,
                    named(o.what),
                    named(o.section),
                    spans[i].map_or(String::new(), |us| format!("{us:.1}")),
                    placed as f64 / 1e6,
                    o.distinct_read as f64 / 1e6,
                    placed as f64 / o.distinct_read as f64,
                );
            }
        }
        if unknown > 0 {
            let _ = writeln!(
                out,
                "\n{unknown} more ops only move data and read rows that an index on the card chooses: how \
                 often they read the same row is not known."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;

    #[test]
    fn only_moves_at_known_places_are_warned_about() {
        let op = |launches, read, hidden, distinct_read| OpInfo {
            label: "op",
            bytes: OpBytes {
                launches,
                read,
                hidden: Hidden {
                    reads: u64::from(hidden > 0),
                    read: hidden,
                    ..Hidden::default()
                },
                ..OpBytes::default()
            },
            distinct_read,
            ..OpInfo::default()
        };
        let report = |ops: Vec<OpInfo>| {
            let t = TraceSamples {
                samples: vec![Vec::new(); ops.len()],
                ops,
                ..TraceSamples::default()
            };
            let mut out = String::new();
            ProfileReport::default().copies_table(&mut out, &t);
            out
        };
        // Nine times over in a move; the same in an op with kernels; four times over, the limit.
        let out = report(vec![
            op(0, 9_000_000, 0, 1_000_000),
            op(1, 9_000_000, 0, 1_000_000),
            op(0, 4_000_000, 0, 1_000_000),
        ]);
        assert!(out.contains("Warning: 1 ops only move data"), "{out}");
        assert!(out.contains("8.0 MB more than they need"), "{out}");
        assert!(
            out.contains("| 0 | op |") && out.contains("| 9.00 | 1.00 | 9.0 |"),
            "{out}"
        );
        assert!(
            !out.contains("| 1 | op |") && !out.contains("| 2 | op |"),
            "{out}"
        );
        // Rows chosen on the card are never called waste.
        let out = report(vec![op(0, 9_000_000, 9_000_000, 0)]);
        assert!(
            !out.contains("Warning") && out.contains("1 more ops"),
            "{out}"
        );
        assert!(report(vec![op(1, 9_000_000, 0, 1_000_000)]).is_empty());
    }
}
