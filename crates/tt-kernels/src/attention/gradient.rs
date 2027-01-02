//! Attention's backward pass up to its last two products ([`attention_gradient`]).

use std::collections::BTreeMap;

use tt_isa::dm::record::{GatherFlags, GatherWord};
use tt_isa::l1::SLOT_BYTES;

use super::kernels::{kernels, JobOf};
use super::plan::{plan_slots, Slots};
use super::{shape_error, Operands, Softmax};
use crate::job::{
    in_rounds, push_block, read_tiles, slot, slot_of_zeros, write_bytes, write_tiles, Entry,
    GatherB, ListNames,
};
use crate::matmul::{self, Arithmetic, SrcRoute, Staging};
use crate::sfpu::{kernel as sk, reduce};
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Job, Result, Work};

/// The operands of one head, each the top-left element of its block: `q` of its `[t, d]` queries, `k` of its
/// `[l, d]` keys, `v` of its `[l, dv]` values and `grad` of the `[t, dv]` gradient of its result.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GradientHead {
    pub q: [usize; 2],
    pub k: [usize; 2],
    pub v: [usize; 2],
    pub grad: [usize; 2],
}

/// What [`attention_gradient`] is asked for.
#[derive(Copy, Clone)]
pub struct Gradient<'a> {
    /// `mask` is `[t, l]`, `true` where a position is not attended, the same for every head.
    pub of: Operands<'a>,
    /// The gradient of the attention's result.
    pub grad: &'a DramTensor,
    pub heads: &'a [GradientHead],
    /// `[t, d, l, dv]`: a head's queries, their width, its keys and its values' width.
    pub dims: [usize; 4],
    /// The mask attends no position past `i + l - t` for query `i`: what lies past it is not computed.
    pub causal: bool,
    pub scale: f32,
    pub how: Arithmetic,
}

/// What [`attention_gradient`] makes, head `i`'s rows from `i t`.
pub struct Gradients {
    /// `[heads t, l]`: the probabilities `P`, whose transpose by `grad` is the values' gradient.
    pub probabilities: DramTensor,
    /// `[heads t, l]`: the scores' gradient `S`, scaled, whose transpose by the queries is the keys' gradient.
    pub scores: DramTensor,
    /// `[heads t, d]`: the queries' gradient, `S K`.
    pub queries: DramTensor,
}

/// What a job costs its unit beside its tiles, and a tile of scores, in nanoseconds: thirteen kernels' launches, and
/// the ops this one replaces by their compute role's cycles (card 0, `1798848959`). They choose how the rows are
/// dealt and never what is computed.
const JOB_NS: u64 = 45_000;
const TILE_NS: u64 = 9_000;

impl Gradient<'_> {
    /// The tiles of keys that tile row `i` of a head's queries sees.
    fn seen(&self, i: usize) -> usize {
        let [t, _, l, _] = self.dims;
        match self.causal {
            true => (l / 32 + i + 1).saturating_sub(t / 32).clamp(1, l / 32),
            false => l / 32,
        }
    }

    /// The tile pairs of the op's three products.
    pub(crate) fn pairs(&self) -> usize {
        let [t, d, _, dv] = self.dims;
        let seen: usize = (0..t / 32).map(|i| self.seen(i)).sum();
        self.heads.len() * seen * (2 * d + dv) / 32
    }

    /// The heads' rows in runs of up to `rows` tile rows, each as wide as its last row sees.
    fn runs(&self, rows: usize) -> Vec<Run> {
        let tile_rows = self.dims[0] / 32;
        (0..self.heads.len())
            .flat_map(|head| (0..tile_rows).step_by(rows).map(move |first| (head, first)))
            .map(|(head, first)| {
                let rows = rows.min(tile_rows - first);
                Run {
                    head,
                    first,
                    rows,
                    seen: self.seen(first + rows - 1),
                }
            })
            .collect()
    }

    /// The runs of each of `units`: of the lengths a job holds, the one whose longest unit is done first. Long runs
    /// share their keys' reads and their kernels' launches, short ones compute less past a causal mask's edge and
    /// deal evenly.
    fn dealt(&self, units: usize) -> Vec<Vec<Run>> {
        let [t, d, l, dv] = self.dims;
        let tiles = [d / 32, l / 32, dv / 32];
        (0..=(t / 32).ilog2())
            .map(|power| 1 << power)
            .take_while(|&rows| fits_rows(tiles, rows))
            .map(|rows| by_shape(self.runs(rows), units))
            .min_by_key(|dealt| dealt.iter().map(|unit| cost(unit)).max())
            .unwrap_or_default()
    }
}

/// `rows` tile rows of a head's queries from tile row `first`, against the first `seen` tiles of its keys: a job.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Run {
    head: usize,
    first: usize,
    rows: usize,
    seen: usize,
}

impl Run {
    /// What its kernels depend on.
    fn shape(&self) -> [usize; 2] {
        [self.rows, self.seen]
    }

    fn cost(&self) -> u64 {
        JOB_NS + TILE_NS * (self.rows * self.seen) as u64
    }
}

fn cost(runs: &[Run]) -> u64 {
    runs.iter().map(Run::cost).sum()
}

/// `runs` dealt to `units`, a unit's all of one shape where there are units for each. A shape's kernels are 21 to 27 KB
/// for 2 to 8 tiles of keys. Dealt without regard to shape, most units held all four of a LoRA step's, and its
/// trace read programs again in every replay (card 0, `1798861765`).
fn by_shape(runs: Vec<Run>, units: usize) -> Vec<Vec<Run>> {
    let mut shapes: BTreeMap<[usize; 2], Vec<Run>> = BTreeMap::new();
    for run in runs {
        shapes.entry(run.shape()).or_default().push(run);
    }
    let units = units.max(1);
    let mut shapes: Vec<Vec<Run>> = match shapes.len() <= units {
        true => shapes.into_values().collect(),
        false => vec![shapes.into_values().flatten().collect()],
    };
    // A unit each, and every other to the shape whose busiest unit has the most to do.
    let mut given = vec![1; shapes.len()];
    let busiest = |runs: &[Run], units: usize| match runs.first() {
        Some(run) => run.cost() * runs.len().div_ceil(units) as u64,
        None => 0,
    };
    for _ in shapes.len()..units {
        let last = (0..shapes.len()).max_by_key(|&i| busiest(&shapes[i], given[i]));
        given[last.unwrap_or(0)] += 1;
    }
    let mut dealt = Vec::with_capacity(units);
    for (runs, units) in shapes.iter_mut().zip(given) {
        let mut of_shape = vec![Vec::new(); units];
        for (n, run) in runs.drain(..).enumerate() {
            of_shape[n % units].push(run);
        }
        dealt.append(&mut of_shape);
    }
    dealt
}

/// Whether a job holds `rows` tile rows of queries against `nt` tiles of keys.
fn fits_rows(tiles @ [kt, nt, dvt]: [usize; 3], rows: usize) -> bool {
    let kv_slot = SrcRoute::Tf32FromFp32.b_slot();
    let product = |inner: usize, cols: usize| {
        let of = [1, inner, rows * cols];
        matmul::plan_layout_in(of, tt_isa::tile::L1Format::Fp32, Staging::Slots).is_ok()
    };
    plan_slots(tiles, rows, kv_slot, Softmax::Gradient).is_some()
        && reduce::plan_layout(rows, nt).is_ok()
        && sk::plan_layout(rows * nt, sk::Operands::Binary).is_ok()
        && product(kt, nt)
        && product(dvt, nt)
        && product(nt, kt)
}

/// Whether [`attention_gradient`] takes heads of these dims (`[t, d, l, dv]`): whole tiles, and one tile row of
/// queries with all its keys and values inside the data arena.
pub fn gradient_fits(dims: [usize; 4]) -> bool {
    let [_, d, l, dv] = dims;
    dims.iter().all(|&x| x > 0 && x % 32 == 0) && fits_rows([d / 32, l / 32, dv / 32], 1)
}

/// The backward pass of `O = P V`, `P = softmax(scale Q K^T, masked)`, for the gradient `G` of `O`, as one op:
/// `P`, `S = P (A - rowsum(P A)) scale` with `A = G V^T`, and the queries' gradient `S K`. The keys' gradient is then
/// `S^T Q` and the values' `P^T G`, products over whole heads that the caller runs. Bit for bit the steps
/// `burn_tt::attention`'s backward pass composes, for finite operands: what a causal mask hides is not computed, and is
/// zero.
///
/// A job is a run of a head's tile rows, thirteen kernels over tiles that stay in L1 ([`Softmax::Gradient`]).
///
/// Refused unless [`gradient_fits`], for other operands than F32 on the TF32 route, and where the unpacker may not
/// transpose (`unpack_b`): the keys lie once in L1 and are read both ways.
pub fn attention_gradient(
    alloc: &mut DramAlloc,
    asked: &Gradient<'_>,
    units: usize,
    unpack_b: bool,
) -> Result<(Work, [DramTensor; 2])> {
    check(asked, unpack_b)?;
    let [t, d, l, _] = asked.dims;
    let rows = asked.heads.len() * t;
    let made = Gradients {
        probabilities: DramTensor::alloc(alloc, rows, l)?,
        scores: DramTensor::alloc(alloc, rows, l)?,
        queries: DramTensor::alloc(alloc, rows, d)?,
    };
    let mut lists = Vec::with_capacity(units);
    for runs in asked.dealt(units) {
        let jobs = runs.iter().map(|run| job(asked, run, &made));
        lists.push(jobs.collect::<Result<Vec<Job>>>()?);
    }
    let Operands { q, k, v, mask } = asked.of;
    let Gradients {
        probabilities,
        scores,
        queries,
    } = made;
    let desc = crate::graph::OpDesc::new(
        "attention_gradient",
        [q, k, v, mask, asked.grad],
        [&probabilities, &scores, &queries],
    );
    let work = Work {
        desc,
        out: queries,
        jobs: in_rounds(lists, units),
    };
    Ok((work, [probabilities, scores]))
}

fn check(asked: &Gradient<'_>, unpack_b: bool) -> Result<()> {
    let Operands { q, k, v, mask } = asked.of;
    let dims @ [t, _, l, _] = asked.dims;
    for (operand, what) in [
        (q, "an attention gradient's queries"),
        (k, "an attention gradient's keys"),
        (v, "an attention gradient's values"),
        (asked.grad, "an attention gradient's result's gradient"),
    ] {
        operand.expect(what, Elem::F32)?;
    }
    mask.expect("an attention gradient's mask", Elem::Bool)?;
    if asked.how.route != SrcRoute::Tf32FromFp32 || !unpack_b {
        return Err(shape_error(format!(
            "a gradient on route {:?}, the unpacker's transpose {unpack_b}",
            asked.how.route
        )));
    }
    if asked.heads.is_empty() || [mask.rows, mask.cols] != [t, l] || !gradient_fits(dims) {
        return Err(shape_error(format!(
            "the gradient of {} heads of {dims:?} under a [{}, {}] mask",
            asked.heads.len(),
            mask.rows,
            mask.cols
        )));
    }
    Ok(())
}

const LISTS: ListNames = ListNames {
    reads: "attention gradient gather",
    writes: "attention gradient scatter",
};

/// The job of `run`.
fn job(asked: &Gradient<'_>, run: &Run, made: &Gradients) -> Result<Job> {
    let [t, d, l, dv] = asked.dims;
    let tiles = [d / 32, run.seen, dv / 32];
    let steps = kernels(JobOf {
        tiles,
        heads: run.rows,
        rows: 32,
        scale: asked.scale.into(),
        how: asked.how,
        unpack_b: true,
        softmax: Softmax::Gradient,
    })?;
    let kv_slot = asked.how.route.b_slot();
    let at = plan_slots(tiles, run.rows, kv_slot, Softmax::Gradient)
        .ok_or_else(|| shape_error("the job does not fit L1"))?;
    let hidden = l / 32 - run.seen;
    let zeros = (hidden > 0).then_some(at.zeros);
    let gather = gather(asked, run, &at, zeros)?;
    let to = run.head * t + run.first * 32;
    let mut writes = Vec::with_capacity(3 + 2 * run.rows * (3 + hidden));
    let rows = [run.rows * 32, d];
    writes.extend(write_tiles(
        &made.queries,
        [to, 0],
        rows,
        at.o,
        "a run's S K",
    )?);
    for (out, from) in [(&made.probabilities, at.t), (&made.scores, at.s)] {
        for i in 0..run.rows {
            let (row, from) = (to + i * 32, slot(from, i * run.seen));
            writes.extend(write_tiles(
                out,
                [row, 0],
                [32, run.seen * 32],
                from,
                "a row's scores",
            )?);
            writes.extend(zeros.into_iter().flat_map(|zeros| {
                (run.seen..l / 32)
                    .map(move |j| write_bytes(zeros, out.tile(row / 32, j), 0..SLOT_BYTES, i + j))
            }));
        }
    }
    let mut job = Job::new();
    push_block(&mut job, LISTS, gather, steps.iter().cloned(), writes);
    crate::tensor::share_semaphore_init(&mut job);
    Ok(job)
}

/// A run's tile rows of queries, mask and gradient, and the keys and values they see, each as its transpose is read.
fn gather(asked: &Gradient<'_>, run: &Run, at: &Slots, zeros: Option<u32>) -> Result<Vec<Entry>> {
    let Operands { q, k, v, mask } = asked.of;
    let [_, d, _, dv] = asked.dims;
    let head = &asked.heads[run.head];
    let [first, rows, seen] = [run.first * 32, run.rows * 32, run.seen * 32];
    let down = |[r, c]: [usize; 2]| [r + first, c];
    let mut gather = Vec::with_capacity(21);
    gather.extend(read_tiles(
        q,
        down(head.q),
        [rows, d],
        at.q,
        "a run's queries",
    )?);
    gather.extend(read_tiles(
        mask,
        [first, 0],
        [rows, seen],
        at.mask,
        "a run's mask",
    )?);
    let of_grad = down(head.grad);
    gather.extend(read_tiles(
        asked.grad,
        of_grad,
        [rows, dv],
        at.grad,
        "a run's gradient",
    )?);
    let unread = q.tensor_ref().encode();
    for (a, b, inner, from) in [
        (
            at.q,
            at.k,
            d,
            block_ref(k, head.k, [seen, d], "a head's keys")?,
        ),
        (
            at.grad,
            at.v,
            dv,
            block_ref(v, head.v, [seen, dv], "a head's values")?,
        ),
    ] {
        let transposed = GatherB {
            a,
            b,
            inner: inner / 32,
            cols: run.seen,
            word: GatherWord::default()
                .with(GatherFlags::B_TRANSPOSED | GatherFlags::B_UNPACK_TRANSPOSE),
        };
        gather.extend(transposed.record(unread, from.encode()));
    }
    if let Some(slot) = zeros {
        gather.extend(slot_of_zeros(slot));
    }
    Ok(gather)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(head: usize, first: usize, rows: usize, seen: usize) -> Run {
        Run {
            head,
            first,
            rows,
            seen,
        }
    }

    /// 128 heads of eight tile rows in pairs, as a step of SmolLM2-1.7B has them.
    fn pairs() -> Vec<Run> {
        let of_head = |head| (0..4).map(move |i| run(head, 2 * i, 2, 2 * i + 2));
        (0..128).flat_map(of_head).collect()
    }

    #[test]
    fn every_run_is_dealt_once_and_a_unit_has_one_shape() {
        for units in [4, 7, 120, 600] {
            let dealt = by_shape(pairs(), units);
            assert_eq!(dealt.len(), units);
            let one_shape = |unit: &Vec<Run>| unit.iter().all(|r| r.shape() == unit[0].shape());
            assert!(dealt.iter().all(one_shape), "{units} units");
            let mut all: Vec<Run> = dealt.into_iter().flatten().collect();
            all.sort_by_key(|r| (r.head, r.first));
            assert_eq!(all, pairs());
        }
        // Fewer units than shapes.
        let few = by_shape(pairs(), 3);
        assert_eq!(few.iter().map(Vec::len).sum::<usize>(), pairs().len());
    }

    #[test]
    fn the_busiest_unit_has_little_more_than_its_share() {
        let busiest = by_shape(pairs(), 120).iter().map(|unit| cost(unit)).max();
        let share = cost(&pairs()) / 120;
        let busiest = busiest.expect("units");
        assert!(busiest * 100 <= share * 110, "{busiest} ns for {share}");
    }

    #[test]
    fn whole_tiles_that_fit_one_row_are_taken() {
        assert!(gradient_fits([256, 64, 256, 64]));
        assert!(!gradient_fits([250, 64, 256, 64]));
        assert!(!gradient_fits([0, 64, 256, 64]));
        // A head's keys and values alone pass the arena.
        assert!(!gradient_fits([4096, 64, 4096, 64]));
    }
}
