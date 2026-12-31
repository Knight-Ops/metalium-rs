//! The pieces of a chain added up, and their quotient.

use tt_isa::dm::TILE_SLOT;

use super::roles::binary;
use super::{error, job, partial_cols, read_row, tile_row, write_row, Merge};
use crate::job::{in_rounds, slot, Entry};
use crate::kind;
use crate::l1::Requirements;
use crate::sfpu::ops::kind_sfpu;
use crate::tensor::{DramTensor, Elem, Job, Result};

/// Each merge's pieces added in order, `O / L` written at its items' rows of `out`: the items dealt
/// over `units` units, as many a job as even shares give.
pub fn attention_bounded_merge(
    partials: &DramTensor,
    out: &DramTensor,
    merges: &[Merge],
    dv: usize,
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    partials.expect("a bounded attention's pieces", Elem::F32)?;
    out.expect("a bounded attention's result", Elem::F32)?;
    let g = merges.first().map_or(0, |m| m.o.len());
    let n = merges.first().map_or(0, |m| m.pieces.len());
    let sound = |m: &Merge| {
        m.o.len() == g
            && m.pieces.len() == n
            && m.o.iter().all(|&r| tile_row(r, dv, [out.rows, out.cols]))
            && m.pieces.iter().all(|&p| (p + 1) * g * 32 <= partials.rows)
    };
    if g == 0 || n < 2 || partials.cols != partial_cols(dv) {
        return Err(error(format!("{} merges of {n} pieces", merges.len())));
    }
    if let Some(m) = merges.iter().find(|m| !sound(m)) {
        return Err(error(format!("merge {m:?}")));
    }
    let dvt = dv / 32;
    // Every item with the rows its pieces hold it at.
    let items: Vec<([usize; 2], Vec<usize>)> = merges
        .iter()
        .flat_map(|m| {
            m.o.iter().enumerate().map(|(i, &o)| {
                let at = m.pieces.iter().map(|p| (p * g + i) * 32);
                (o, at.collect())
            })
        })
        .collect();
    let mut lists = Vec::new();
    let mut plans = std::collections::HashMap::new();
    for items in crate::tensor::runs(items.len(), units, usize::MAX)
        .into_iter()
        .map(|r| &items[r])
    {
        let m = items.len();
        if m == 0 {
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(plan_of) = plans.entry(m) {
            let mut req = Requirements::new(1);
            let tiles = (m * (dvt + 1)) as u64 * TILE_SLOT;
            let [sum, next] = ["bounded merge sum", "bounded merge next"]
                .map(|n| req.scratch(n, tiles, tt_isa::dram::ALIGN, 0..1));
            let plan = req
                .plan(crate::l1::arena())
                .map_err(|e| error(format!("{e:?}")))?;
            let (sum, next) = (plan.addr(sum), plan.addr(next));
            let l = slot(sum, m * dvt);
            plan_of.insert((
                [sum, next],
                binary(kind::ADD, m * (dvt + 1), [sum, next, sum], None)?,
                binary(kind_sfpu::DIV, m * dvt, [sum, l, next], Some(dvt))?,
            ));
        }
        let ([sum, next], add, divide) = &plans[&m];
        // Every item's `O`, then every item's `L`.
        let state = |piece: usize, base: u32| -> Result<Vec<Entry>> {
            let mut v = Vec::with_capacity(6 * m);
            for (i, (_, at)) in items.iter().enumerate() {
                let o = slot(base, i * dvt);
                let l = slot(base, m * dvt + i);
                v.extend(read_row(partials, [at[piece], 0], dvt, o)?);
                v.extend(read_row(partials, [at[piece], dv], 1, l)?);
            }
            Ok(v)
        };
        let mut jobs = Vec::with_capacity(n - 1);
        for piece in 1..n {
            let mut reads = match piece {
                1 => state(0, *sum)?,
                _ => Vec::new(),
            };
            reads.extend(state(piece, *next)?);
            let mut steps = vec![add.clone()];
            let mut writes = Vec::new();
            if piece + 1 == n {
                steps.push(divide.clone());
                for (i, (o, _)) in items.iter().enumerate() {
                    writes.extend(write_row(out, *o, dvt, slot(*next, i * dvt))?);
                }
            }
            jobs.push(job(reads, steps, writes));
        }
        lists.push(jobs);
    }
    let desc = crate::graph::OpDesc::new("attention_bounded merge", [partials, out], [out]);
    Ok((in_rounds(lists, units), desc))
}

/// `O / L` of `sums` (`[items (dv + 32), 32]`: [`Partials::Beside`]'s tile rows, each summed over its
/// pieces) written at the merges' items' rows of `out`, on up to `units`: a job a tile where there are
/// as many units, each reading its item's weights, else a job an item.
///
/// [`Partials::Beside`]: super::Partials::Beside
pub fn attention_bounded_divide(
    sums: &DramTensor,
    out: &DramTensor,
    merges: &[Merge],
    dv: usize,
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    sums.expect("a bounded attention's sums", Elem::F32)?;
    out.expect("a bounded attention's result", Elem::F32)?;
    let items: Vec<[usize; 2]> = merges.iter().flat_map(|m| m.o.iter().copied()).collect();
    let fit = items.iter().all(|&r| tile_row(r, dv, [out.rows, out.cols]));
    if [sums.rows, sums.cols] != [items.len() * partial_cols(dv), 32] || !fit {
        return Err(error(format!("{} items' sums", items.len())));
    }
    let dvt = dv / 32;
    let n = if items.len() * dvt <= units { 1 } else { dvt };
    let mut req = Requirements::new(1);
    let [o, l, y] = [("sum", n), ("weight", 1), ("quotient", n)]
        .map(|(n, t)| req.scratch(n, t as u64 * TILE_SLOT, tt_isa::dram::ALIGN, 0..1));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| error(format!("{e:?}")))?;
    let [o, l, y] = [o, l, y].map(|r| plan.addr(r));
    let divide = binary(kind_sfpu::DIV, n, [o, l, y], Some(n))?;
    let mut lists = Vec::with_capacity(items.len() * dvt / n);
    let parts = (0..items.len()).flat_map(|i| (0..dvt).step_by(n).map(move |first| (i, first)));
    for (i, first) in parts {
        let mut reads = Vec::new();
        let tiles = (0..n).map(|j| (first + j, slot(o, j)));
        for (j, to) in tiles.chain([(dvt, l)]) {
            reads.extend(read_row(sums, [(i * (dvt + 1) + j) * 32, 0], 1, to)?);
        }
        let [row, col] = items[i];
        let writes = write_row(out, [row, col + 32 * first], n, y)?.to_vec();
        lists.push(vec![job(reads, vec![divide.clone()], writes)]);
    }
    let desc = crate::graph::OpDesc::new("attention_bounded divide", [sums, out], [out]);
    Ok((in_rounds(lists, units), desc))
}
