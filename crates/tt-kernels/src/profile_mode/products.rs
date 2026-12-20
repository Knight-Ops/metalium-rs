//! An op's products as they were planned beside the time they took: how each was cut into pieces of
//! work, what the model that chose it expected, and what else it could have chosen. A wrong choice
//! shows as a product far from its model with a rival the model could not tell from it.

use std::fmt::Write as _;

use super::{named, OpInfo, ProfileReport, TraceSamples};
use crate::tensor::ProductPlan;

/// `1x3x1`.
fn by(tiles: [usize; 3]) -> String {
    let [m, k, n] = tiles;
    format!("{m}x{k}x{n}")
}

/// One product in words: `8x256x1 tiles, block stream of 1x3x1, 86 chunks a job`.
pub fn name(p: &ProductPlan) -> String {
    let items = match p.items {
        1 => String::new(),
        n => format!("{n} of "),
    };
    format!(
        "{items}{} tiles, {} of {}, {} chunks a job",
        by(p.tiles),
        p.form,
        by(p.block),
        p.chunks
    )
}

/// An op's products in words.
pub fn names(o: &OpInfo) -> String {
    o.products.iter().map(name).collect::<Vec<_>>().join("; ")
}

/// What the model expects of all the op's products, one after another, microseconds. `None` where one
/// was not modelled, or there are none.
pub fn modelled_us(o: &OpInfo) -> Option<f64> {
    if o.products.is_empty() {
        return None;
    }
    let units = o.load.units as usize;
    o.products
        .iter()
        .map(|p| Some(p.model_ns? as f64 / 1e3 * p.rounds(units) as f64))
        .sum()
}

impl ProfileReport {
    /// Each product's plan beside its op's time, the ones that took longest over their model first.
    pub(super) fn plans_table(&self, out: &mut String, t: &TraceSamples) {
        let uses = t.uses();
        let mut ops: Vec<(usize, f64, f64, Option<f64>)> = t
            .ops
            .iter()
            .enumerate()
            .filter(|(_, o)| !o.products.is_empty())
            .filter_map(|(i, o)| {
                let u = uses[i]?;
                let (span, work) = (self.us(u.span), self.us(u.slowest_work));
                Some((i, span, work, modelled_us(o)))
            })
            .collect();
        if ops.is_empty() {
            return;
        }
        let over = |o: &(usize, f64, f64, Option<f64>)| o.3.map_or(0.0, |m| o.1 - m);
        ops.sort_by(|a, b| over(b).total_cmp(&over(a)));
        let mut sources = std::collections::BTreeMap::<_, (usize, f64)>::new();
        for (i, span, ..) in &ops {
            let products = &t.ops[*i].products;
            for p in products {
                let e = sources.entry(p.by).or_default();
                e.0 += 1;
                // An op of several products is shared out evenly: their own times are not known.
                e.1 += span / products.len() as f64;
            }
        }
        let sources: Vec<String> = sources
            .iter()
            .map(|(by, (n, us))| format!("{by}: {n} products in {us:.1} us of ops"))
            .collect();
        let _ = writeln!(
            out,
            "\nWho chose each product's block (an op of several is shared out evenly). {}.",
            sources.join("; ")
        );
        let modelled: Vec<_> = ops.iter().filter_map(|o| Some((o.1, o.3?))).collect();
        let _ = writeln!(
            out,
            "\nProducts as planned and as they ran. {} timed ops hold products whose time was \
             modelled: {:.1} us modelled, {:.1} us measured (with whatever was joined to them). A \
             job runs its chunks one after another. `tied`: blocks the model puts at the very same \
             time as the one that ran, which it therefore chose by no reason of time.\n\n\
             | op | label | measured us | modelled us | times over | product, tiles | how | block | \
             chunks a job | jobs a unit | us a chunk | chosen by | tied | fewest chunks among them | \
             next best |\n|--:|---|--:|--:|--:|---|---|---|--:|--:|--:|---|--:|---|---|",
            modelled.len(),
            modelled.iter().map(|m| m.1).sum::<f64>(),
            modelled.iter().map(|m| m.0).sum::<f64>(),
        );
        let rival = |r: &Option<crate::tensor::Rival>| {
            r.map_or("-".to_string(), |r| {
                format!(
                    "{}, {} chunks, {:.1} us",
                    by(r.block),
                    r.chunks,
                    r.model_ns as f64 / 1e3
                )
            })
        };
        for (i, span, work, model) in ops.into_iter().take(25) {
            let o = &t.ops[i];
            let units = o.load.units as usize;
            let chunks: usize = o
                .products
                .iter()
                .map(|p| p.chunks * p.jobs_a_unit(units))
                .sum();
            for p in &o.products {
                let items = if p.items > 1 {
                    format!("{} of ", p.items)
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "| {i} | {} | {span:.1} | {} | {} | {items}{} | {} | {} | {} | {} | {:.2} | {} | \
                     {} | {} | {} |",
                    named(o.label),
                    model.map_or("-".into(), |m| format!("{m:.1}")),
                    model.map_or("-".into(), |m| format!("{:.1}", span / m.max(1e-3))),
                    by(p.tiles),
                    p.form,
                    by(p.block),
                    p.chunks,
                    p.jobs_a_unit(units),
                    work / chunks.max(1) as f64,
                    p.by,
                    p.tied,
                    rival(&p.fewest),
                    rival(&p.next),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::tensor::{BlockSource, ProductPlan, Rival};

    /// Qwen4's inject product, 8 x 256 x 1 tiles in blocks of 1 x 3 x 1 on eight units: 86 chunks a
    /// job, 394 us of work, 4.6 us a chunk, where the model said 299.6 and 14 other blocks tied.
    /// **Control:** an op without products has no row.
    #[test]
    fn a_product_is_set_beside_its_model() {
        let plan = ProductPlan {
            tiles: [8, 256, 1],
            items: 1,
            units: 120,
            form: "block stream",
            block: [1, 3, 1],
            chunks: 86,
            jobs: 8,
            by: BlockSource::Unmeasured,
            model_ns: Some(299_600),
            tied: 15,
            fewest: Some(Rival {
                block: [1, 128, 1],
                chunks: 2,
                model_ns: 299_600,
            }),
            next: None,
        };
        let op = |label, products: Vec<ProductPlan>| OpInfo {
            label,
            products,
            units: 8,
            load: entries::Entries {
                units: 120,
                ..Default::default()
            },
            ..OpInfo::default()
        };
        let time = OpTime {
            span: 540_000,
            ..OpTime::default()
        };
        let unit = UnitTime {
            work: 531_900,
            ..UnitTime::default()
        };
        let t = TraceSamples {
            ops: vec![op("inject", vec![plan]), op("other", Vec::new())],
            samples: vec![vec![time], vec![time]],
            units: vec![vec![unit], vec![unit]],
            ..TraceSamples::default()
        };
        let report = ProfileReport {
            ticks_per_us: 1350.0,
            ..ProfileReport::default()
        };
        let mut out = String::new();
        report.plans_table(&mut out, &t);
        assert!(
            out.contains(
                "| 0 | inject | 400.0 | 299.6 | 1.3 | 8x256x1 | block stream | 1x3x1 | 86 | 1 | \
                 4.58 | planner, not measured | 15 | 1x128x1, 2 chunks, 299.6 us | - |"
            ),
            "{out}"
        );
        assert!(
            out.contains("planner, not measured: 1 products in 400.0 us of ops"),
            "{out}"
        );
        assert!(!out.contains("| 1 | other |"), "{out}");
        assert_eq!(out.matches("| inject |").count(), 1, "{out}");
    }
}
