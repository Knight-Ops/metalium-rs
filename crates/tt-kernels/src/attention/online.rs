//! Attention over whole rows with a running softmax, a block of keys at a time, and the merge of a
//! chain's pieces.

use std::sync::Arc;

use super::kernels::{kernels, JobOf};
use super::plan::{gathers_of_a_block, kv_format, kv_route, plan_slots, Slots};
use super::{shape_error, Operands, Softmax};
use crate::job::{in_rounds, push_block, read_tiles, slot, write_tiles, Entry, ListNames};
use crate::matmul::{Fidelity, SrcRoute};
use crate::tensor::{
    block_ref, share_semaphore_init, DramAlloc, DramTensor, Elem, Job, Result, Step, Work,
};
use tt_isa::dm::record::GatherWord;

/// [`Softmax::Online`]'s steps as `build_kernels` lays them: the block's part (`0..part`), the
/// combine of parity `p` (`part + p combine..`, `combine` long), the state's start (`init..`, 3
/// long), the result from parity `p` (`result[p]..`, 2 long).
pub(super) struct OnlineSteps {
    part: usize,
    combine: usize,
    init: usize,
    pub(super) result: [usize; 2],
}

/// The online steps' SFPU trim, bit for bit (`docs/learnings/performance-log.md`, the online
/// attention's SFPU trim), always taken: (E) the scale folded into the queries, once a chain, where
/// it is a power of two (`(q s) k = (q k) s` exactly), so a block has no scale step; (A) the
/// combine's column steps (`M`'s merge, its two exponentials, `L`'s update) computed in column 0
/// alone, which is all their readers read ([`crate::sfpu::Scope::column_zero`]); (B1) the exponentials of
/// the scores less their maximum and of `M - M'`, `m_b - M'`, whose arguments are never positive
/// or NaN, with the lower range check alone ([`crate::sfpu::Scope::nonpositive_exponents`]); and `a`
/// and `c` made whole tiles where they are computed (column 0 copied into every column, once a
/// head), so the `O` rescale and `L`'s update hold each head's tile over its run instead of
/// copying the column out again tile by tile.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct OnlineTrim {
    /// The scale is a power of two, so it folds into the queries (E).
    pub(super) fold_scale: bool,
    /// A gate's fault in it, if any.
    pub(super) wrong: Option<TrimFault>,
}

/// What a gate gets wrong in the trim, which must show in its **results**
/// ([`probe_attn_trim_wrong`]).
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TrimFault {
    /// The `O` rescale, whose every column is read, computed in column 0 alone.
    RescaleInOneColumn = 1,
    /// Every head's `O` rescaled by the first head's `c`.
    FirstHeadsRescale = 2,
}

/// [`probe_attn_trim_wrong`]'s setting, 0 for none.
static ATTN_TRIM_WRONG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The trim with `fault` in it, or as it is (`None`, the default): a gate's negative controls.
#[doc(hidden)]
pub fn probe_attn_trim_wrong(fault: Option<TrimFault>) {
    let fault = fault.map_or(0, |f| f as u8);
    ATTN_TRIM_WRONG.store(fault, std::sync::atomic::Ordering::Relaxed);
}

/// The trim the online steps take for `scale`: the fold only for a power of two.
pub(super) fn online_trim(scale: f32) -> OnlineTrim {
    let wrong = ATTN_TRIM_WRONG.load(std::sync::atomic::Ordering::Relaxed);
    OnlineTrim {
        fold_scale: scale.is_normal() && scale.to_bits() & 0x007f_ffff == 0,
        wrong: [TrimFault::RescaleInOneColumn, TrimFault::FirstHeadsRescale]
            .into_iter()
            .find(|&f| f as u8 == wrong),
    }
}

pub(super) const ONLINE_STEPS: OnlineSteps = OnlineSteps {
    part: 7,
    combine: 10,
    init: 27,
    result: [30, 32],
};

/// One chain of [`attention_online`]: `g` query heads of one key/value head, one tile row of
/// positions each, against `blocks` in order, on one unit.
#[derive(Clone, Debug)]
pub struct OnlineChain {
    /// Each head's tile row of queries: its first row in the queries (a multiple of 32).
    pub q: Vec<usize>,
    /// The key/value head's first key and value: `[row, col]` of its position 0.
    pub k: [usize; 2],
    pub v: [usize; 2],
    /// The positions' first mask row (a multiple of 32) where the mask has a row a position.
    pub row: usize,
    /// Each block's first key, in the order the blocks are taken.
    pub blocks: Vec<usize>,
    /// Each head's first result row (a multiple of 32).
    pub o: Vec<usize>,
    /// A piece of a chain (its `blocks` a contiguous part of the chain's): its index among the
    /// pieces of [`attention_online`]'s `partials`, where its last block writes the running state
    /// (`O`, `L`, `M`) instead of `O / L`, for [`attention_online_merge`] to combine. `None`: a
    /// whole chain, its result written at `o`.
    pub partial: Option<usize>,
}

/// One merge of [`attention_online_merge`]: a chain's pieces' states (indices into `partials`, in
/// the chain's block order) combined in that order, `O / L` written at each head's `o`.
#[derive(Clone, Debug)]
pub struct OnlineMerge {
    pub pieces: Vec<usize>,
    pub o: Vec<usize>,
}

/// Columns of [`attention_online`]'s `partials` a head's state takes: `O` (`dv`), then `L` and `M`
/// a tile each (a tile row of 32 positions a head and piece, at rows `(piece g + head) 32`).
pub fn online_partial_cols(dv: usize) -> usize {
    dv + 64
}

/// The negative control of the split's gate: each merge leaves its last piece out (**results
/// wrong**).
static MERGE_DROP_LAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_online_merge_drop_last(on: bool) {
    MERGE_DROP_LAST.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn merge_drop_last() -> bool {
    MERGE_DROP_LAST.load(std::sync::atomic::Ordering::Relaxed)
}

/// Merges [`attention_online_merge`] has built in this process: a gate's proof the split ran.
static ONLINE_MERGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[doc(hidden)]
pub fn online_merges() -> usize {
    ONLINE_MERGES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`attention_online`] takes `g` heads of `d`, blocks of `lb` keys and values of `dv` and
/// `kv`: whole tiles, the scores' runs as long as a head's result (they hold the combine's terms),
/// and the job inside the data arena.
pub fn online_fits([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> bool {
    let Some(route) = kv_route(kv) else {
        return false;
    };
    let tiles = [d / 32, lb / 32, dv / 32];
    [d, lb, dv].iter().all(|&x| x > 0 && x % 32 == 0)
        && lb >= dv
        && plan_slots(tiles, g, route.b_slot(), Softmax::Online { row_mask: true }).is_some()
}

/// The heads of an online attention: `d` wide, over blocks of `lb` keys, with values of `dv`; their
/// scores multiplied by `scale`.
#[derive(Copy, Clone, Debug)]
pub struct OnlineHeads {
    /// `[d, lb, dv]`.
    pub dims: [usize; 3],
    pub scale: f32,
    pub fidelity: Fidelity,
}

impl OnlineHeads {
    fn tiles(&self) -> [usize; 3] {
        self.dims.map(|x| x / 32)
    }

    /// The kernels and the slots of a job of `g` of them, over keys and values in slots of `route`.
    fn job(&self, g: usize, route: SrcRoute, row_mask: bool) -> Result<(Arc<Vec<Step>>, Slots)> {
        let softmax = Softmax::Online { row_mask };
        let steps = kernels(JobOf {
            tiles: self.tiles(),
            heads: g,
            rows: 32,
            scale: self.scale.into(),
            how: (route, self.fidelity).into(),
            unpack_b: true,
            softmax,
        })?;
        let at = plan_slots(self.tiles(), g, route.b_slot(), softmax)
            .ok_or_else(|| shape_error("the job does not fit L1"))?;
        Ok((steps, at))
    }
}

/// Whether a tile row starts at row `x` of `n`.
fn tile_row(x: usize, n: usize) -> bool {
    x % 32 == 0 && x + 32 <= n
}

/// A flash-style attention's whole rows as one op (`Softmax::Online`): for each chain, its `g`
/// heads' tile rows against its blocks in order on one unit, each block a job that reads the
/// block's keys, values and mask once for all `g` heads and folds it into a running maximum, sum
/// and output kept in L1; the last writes `O / L`, each head's 32 rows of `dv` (F32) at its `o`.
/// The queries are read by a chain's first job and stay. `mask` is Bool, one row (every row's) or
/// a row a position from the chains' `row`; `k` and `v` F32 or BF16 (read as they lie).
pub fn attention_online(
    alloc: &mut DramAlloc,
    of: Operands<'_>,
    chains: &[OnlineChain],
    partials: Option<&DramTensor>,
    heads: &OnlineHeads,
    rows: usize,
    units: usize,
) -> Result<Work> {
    let Operands { q, k, v, mask } = of;
    q.expect("an online attention's queries", Elem::F32)?;
    v.expect("an online attention's values", k.elem)?;
    mask.expect("an online attention's mask", Elem::Bool)?;
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let b_format = kv_format(route).map_err(shape_error)?;
    check_chains(of, chains, partials, heads, rows)?;
    let g = chains[0].q.len();
    let out = DramTensor::alloc(alloc, rows, heads.dims[2])?;
    let (steps, at) = heads.job(g, route, mask.rows > 1)?;
    let jobs = ChainJobs {
        of,
        out: &out,
        partials,
        heads,
        b_format,
        steps: &steps,
        at,
    };
    // Each chain's jobs in order on one unit.
    let lists = chains
        .iter()
        .map(|c| (0..c.blocks.len()).map(|b| jobs.block(c, b)).collect())
        .collect::<Result<Vec<Vec<Job>>>>()?;
    Ok(Work {
        desc: match partials {
            Some(p) => crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out, p]),
            None => crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out]),
        },
        jobs: in_rounds(lists, units),
        out,
    })
}

/// Whether [`attention_online`] can run `chains`: each inside its operands and its result, and no two
/// writing one row.
fn check_chains(
    Operands { q, k, v, mask }: Operands<'_>,
    chains: &[OnlineChain],
    partials: Option<&DramTensor>,
    heads: &OnlineHeads,
    rows: usize,
) -> Result<()> {
    let [d, lb, dv] = heads.dims;
    let g = chains.first().map_or(0, |c| c.q.len());
    if g == 0 || !online_fits([d, lb, dv], g, k.elem) || q.cols != d {
        return Err(shape_error(format!(
            "{} chains of {g} heads of {d} over blocks of {lb} keys, values of {dv}",
            chains.len()
        )));
    }
    for c in chains {
        let bad = c.q.len() != g
            || c.o.len() != g
            || c.blocks.is_empty()
            || c.q.iter().any(|&r| !tile_row(r, q.rows))
            || c.o.iter().any(|&r| !tile_row(r, rows))
            || (mask.rows > 1 && !tile_row(c.row, mask.rows))
            || c.partial.is_some_and(|pi| {
                partials.is_none_or(|p| {
                    p.elem != Elem::F32
                        || p.cols != online_partial_cols(dv)
                        || (pi + 1) * g * 32 > p.rows
                })
            })
            || c.blocks.iter().any(|&c0| {
                c0 % 32 != 0
                    || c0 + lb > mask.cols
                    || c.k[0] + c0 + lb > k.rows
                    || c.v[0] + c0 + lb > v.rows
                    || c.k[1] + d > k.cols
                    || c.v[1] + dv > v.cols
            });
        if bad {
            return Err(shape_error(format!("chain {c:?}")));
        }
    }
    let mut written: Vec<usize> = chains
        .iter()
        .filter(|c| c.partial.is_none())
        .flat_map(|c| c.o.iter().copied())
        .collect();
    written.sort_unstable();
    if written.windows(2).any(|w| w[0] == w[1]) {
        return Err(shape_error("two chains' rows written to one row"));
    }
    Ok(())
}

/// What the jobs of an online attention's chains are made from.
struct ChainJobs<'a> {
    of: Operands<'a>,
    out: &'a DramTensor,
    partials: Option<&'a DramTensor>,
    heads: &'a OnlineHeads,
    b_format: GatherWord,
    steps: &'a [Step],
    at: Slots,
}

impl ChainJobs<'_> {
    /// The job of block `b` of `chain`.
    fn block(&self, chain: &OnlineChain, b: usize) -> Result<Job> {
        let mut writes = Vec::new();
        if b + 1 == chain.blocks.len() {
            if let (Some(piece), Some(p)) = (chain.partial, self.partials) {
                writes = self.write_state(chain, piece, p)?;
            }
            if chain.partial.is_none() {
                writes.extend(write_results(&self.at, self.out, &chain.o)?);
            }
        }
        let mut job = Job::new();
        let (gather, kernels) = (self.gather(chain, b)?, self.kernels(chain, b));
        push_block(
            &mut job,
            LISTS,
            gather,
            kernels.into_iter().cloned(),
            writes,
        );
        share_semaphore_init(&mut job);
        Ok(job)
    }

    /// The block's mask, keys and values, after the chain's queries on its first.
    fn gather(&self, chain: &OnlineChain, b: usize) -> Result<Vec<Entry>> {
        let (Operands { q, k, v, mask }, at) = (self.of, &self.at);
        let ([d, lb, dv], tiles) = (self.heads.dims, self.heads.tiles());
        let c0 = chain.blocks[b];
        let mut gather = Vec::with_capacity(16 + 3 * chain.q.len());
        if b == 0 {
            for (i, &r) in chain.q.iter().enumerate() {
                let (to, what) = (slot(at.q, i * tiles[0]), "a head's tile row of queries");
                gather.extend(read_tiles(q, [r, 0], [32, d], to, what)?);
            }
        }
        gather.extend(if mask.rows > 1 {
            let from = [chain.row, c0];
            read_tiles(mask, from, [32, lb], at.mask, "a block's mask")?
        } else {
            read_tiles(mask, [0, c0], [1, lb], at.mask, "a block's mask row")?
        });
        let (from_k, from_v) = ([chain.k[0] + c0, chain.k[1]], [chain.v[0] + c0, chain.v[1]]);
        let rk = block_ref(k, from_k, [lb, d], "a block's keys")?;
        let rv = block_ref(v, from_v, [lb, dv], "a block's values")?;
        let (rq, block) = (q.tensor_ref().encode(), [rk.encode(), rv.encode()]);
        let records = gathers_of_a_block(at, tiles, self.b_format, rq, block);
        gather.extend(records.into_iter().flatten());
        Ok(gather)
    }

    /// The state started on the first block; each block's part, then the combine of its parity; after the
    /// last, the result from the parity it left.
    fn kernels(&self, chain: &OnlineChain, b: usize) -> Vec<&Step> {
        let OnlineSteps {
            part,
            combine,
            init,
            result,
        } = ONLINE_STEPS;
        let (steps, nb, p) = (self.steps, chain.blocks.len(), b % 2);
        let folded = online_trim(self.heads.scale).fold_scale;
        let mut chosen: Vec<&Step> = Vec::new();
        if b == 0 {
            chosen.extend(&steps[init..init + 3]);
            if folded {
                // The queries scaled once, before the chain's first products.
                chosen.push(&steps[1]);
            }
        }
        // Folded, the part has no scale step.
        let of_the_part = steps[..part].iter().enumerate();
        chosen.extend(
            of_the_part
                .filter(|&(i, _)| !(folded && i == 1))
                .map(|(_, s)| s),
        );
        chosen.extend(&steps[part + p * combine..part + (p + 1) * combine]);
        if b + 1 == nb && chain.partial.is_none() {
            let r = result[nb % 2];
            chosen.extend(&steps[r..r + 2]);
        }
        chosen
    }

    /// The state of piece `piece` from the parity its last combine left, each head's `O` (`dvt` tiles),
    /// `L` and `M` (a tile each) on its tile row of `to`.
    fn write_state(
        &self,
        chain: &OnlineChain,
        piece: usize,
        to: &DramTensor,
    ) -> Result<Vec<Entry>> {
        let (at, s) = (&self.at, chain.blocks.len() % 2);
        let (state, dvt) = ([at.os[s], at.ls[s], at.mm[s]], self.heads.tiles()[2]);
        let mut writes = Vec::new();
        for (from, row, cols) in state_of_a_piece(state, piece, chain.q.len(), dvt) {
            writes.extend(write_tiles(to, row, cols, from, "a piece's state")?);
        }
        Ok(writes)
    }
}

/// The pieces of split chains ([`OnlineChain::partial`]) combined, each [`OnlineMerge`] on one unit:
/// the first piece's state (`O`, `L`, `M`) read as the running state, each next piece's as a
/// block's (`o_b`, `l_b`, `m_b`) and folded in by [`attention_online`]'s own combine steps, in the
/// chain's block order; the last writes `O / L` at each head's `o` in `out`, in place (the rows
/// [`attention_online`] left to the pieces). The same steps as a whole chain's, in another
/// association: [`Softmax::Online`]'s performance contract (ADR 0008), each block's weight through
/// at most as many exponentials and roundings as along the whole chain.
pub fn attention_online_merge(
    partials: &DramTensor,
    out: &DramTensor,
    merges: &[OnlineMerge],
    g: usize,
    kv: Elem,
    heads: &OnlineHeads,
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    partials.expect("an online attention's pieces", Elem::F32)?;
    out.expect("an online attention's result", Elem::F32)?;
    let route = kv_route(kv).ok_or_else(|| shape_error(format!("keys and values of {kv:?}")))?;
    let [d, lb, dv] = heads.dims;
    if g == 0
        || !online_fits([d, lb, dv], g, kv)
        || partials.cols != online_partial_cols(dv)
        || out.cols != dv
        || merges.iter().any(|m| {
            m.pieces.len() < 2
                || m.o.len() != g
                || m.o.iter().any(|&r| !tile_row(r, out.rows))
                || m.pieces.iter().any(|&p| (p + 1) * g * 32 > partials.rows)
        })
    {
        return Err(shape_error(format!(
            "{} merges of {g} heads into [{}, {}] from [{}, {}]",
            merges.len(),
            out.rows,
            out.cols,
            partials.rows,
            partials.cols
        )));
    }
    let dvt = dv / 32;
    let (steps, at) = heads.job(g, route, true)?;
    let OnlineSteps {
        part,
        combine,
        result,
        ..
    } = ONLINE_STEPS;
    let state = |piece: usize, to: [u64; 3]| -> Result<Vec<Entry>> {
        let mut entries = Vec::with_capacity(9 * g);
        for (to, row, cols) in state_of_a_piece(to, piece, g, dvt) {
            entries.extend(read_tiles(partials, row, cols, to, "a piece's state")?);
        }
        Ok(entries)
    };
    let mut lists = Vec::with_capacity(merges.len());
    for merge in merges {
        let pieces: &[usize] = if merge_drop_last() {
            &merge.pieces[..merge.pieces.len() - 1]
        } else {
            &merge.pieces
        };
        let folds = pieces.len() - 1;
        let mut jobs = Vec::with_capacity(folds.max(1));
        for j in 1..=folds.max(1) {
            let mut gather = Vec::new();
            if j == 1 {
                gather.extend(state(pieces[0], [at.os[0], at.ls[0], at.mm[0]])?);
            }
            if j <= folds {
                gather.extend(state(pieces[j], [at.o, at.sum, at.max])?);
            }
            let mut chosen: Vec<&Step> = Vec::new();
            if j <= folds {
                let p = (j - 1) % 2;
                chosen.extend(&steps[part + p * combine..part + (p + 1) * combine]);
            }
            let mut writes = Vec::new();
            if j == folds.max(1) {
                let r = result[folds % 2];
                chosen.extend(&steps[r..r + 2]);
                writes = write_results(&at, out, &merge.o)?;
            }
            let mut job = Job::new();
            let kernels = chosen.into_iter().cloned();
            push_block(&mut job, MERGE_LISTS, gather, kernels, writes);
            share_semaphore_init(&mut job);
            jobs.push(job);
        }
        lists.push(jobs);
    }
    ONLINE_MERGES.fetch_add(merges.len(), std::sync::atomic::Ordering::Relaxed);
    let desc = crate::graph::OpDesc::new("attention_online merge", [partials, out], [out]);
    Ok((in_rounds(lists, units), desc))
}

const LISTS: ListNames = ListNames {
    reads: "online attention gather",
    writes: "online attention scatter",
};
const MERGE_LISTS: ListNames = ListNames {
    reads: "online attention merge gather",
    writes: "online attention merge scatter",
};

/// Where the running state of piece `piece` of a chain of `g` heads lies in the pieces' tensor, head by
/// head: `O` (`dvt` tiles) at the slots `o`, `L` and `M` (a tile each) at `l` and `m`, each with its
/// place and its extent there ([`online_partial_cols`]).
fn state_of_a_piece(
    [o, l, m]: [u64; 3],
    piece: usize,
    g: usize,
    dvt: usize,
) -> impl Iterator<Item = (u64, [usize; 2], [usize; 2])> {
    (0..g).flat_map(move |i| {
        let row = (piece * g + i) * 32;
        [
            (slot(o, i * dvt), 0, dvt),
            (slot(l, i), dvt, 1),
            (slot(m, i), dvt + 1, 1),
        ]
        .map(|(at, col, tiles)| (at, [row, col * 32], [32, tiles * 32]))
    })
}

/// Each head's `O / L`, which the last kernel leaves in the scores' slots, written at its rows of `out`.
fn write_results(at: &Slots, out: &DramTensor, rows: &[usize]) -> Result<Vec<Entry>> {
    let dvt = out.cols / 32;
    let mut writes = Vec::with_capacity(3 * rows.len());
    for (i, &row) in rows.iter().enumerate() {
        let (from, what) = (slot(at.s, i * dvt), "a head's tile row out");
        writes.extend(write_tiles(out, [row, 0], [32, out.cols], from, what)?);
    }
    Ok(writes)
}
