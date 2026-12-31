//! Attention over many positions whose scores are bounded, one kernel a block of keys
//! ([`attention_bounded`]).
//!
//! A softmax subtracts its row's maximum so that no exponential overflows. Where the scores cannot
//! be large there is nothing to subtract: queries and keys of bounded norms give `|q k|` a bound
//! ([`MAX_SCORE`]) under which `e^s` and a sum of 2^20 of them are ordinary FP32 numbers. Then `softmax(S) V = (e^S V) / (e^S 1)`, both sums run over the keys in any order, and
//! blocks of keys (on one unit or several) combine by addition alone: no running maximum, no
//! rescale, no exponential of a difference of maxima.
//!
//! **A block** (`lb` keys, `g` items: a query head's tile row of positions each, all of one
//! key/value head) is one launch of the three roles, in two phases:
//!
//! 1. `P = exp((q K^T + bias) scale)`: the products of a tile of `P` accumulate in `Dst`, the SFPU
//!    exponentiates them there ([`exp_code`], in the role [`exp_on`] names), and the tile is packed to L1. The bias (a mask:
//!    zero for a key seen, [`MASKED`] for one that is not) is one more `K` tile of the same
//!    product: `S += E M^T`, `E` ones in column 0 where column 0 of `M` serves every row, or the
//!    identity where each row has its own.
//! 2. `O += P V` and `L += P 1`: one product by `V` with a tile of ones beside it, continuing from
//!    the partials in L1. `L` comes out in every column of its tile.
//!
//! The unpack role enters phase 2 once the pack role has packed all of `P` (`stored`). After a
//! chain's last block `O / L` is written, or, for a piece of a chain, `O` and `L` themselves, which
//! [`attention_bounded_merge`] adds up.
//!
//! **Reads.** A block's keys and values lie in one half of their slots while the kernel before works from
//! the other. Many units read the same blocks (every tile row of a chunk's positions, the same cache):
//! in groups of [`SHARED`] one reads them from GDDR and the others copy them from its L1, handed
//! over by credits (`shared_reads`). The session then takes the op as linked, a chain one job.
//!
//! **Contract.** The performance contract (ADR 0008): deterministic, not bit for bit the softmax
//! composed. Each step's arithmetic is a product's of the engine or an SFPU program's of this
//! crate, so a gate predicts the result exactly from their models (`step397_attention_bounded`).
//! The caller answers for the bound: [`MAX_SCORE`], and at least one key seen by every row.

use crate::attention::{kv_format, kv_route};
use crate::job::{in_rounds, push_block, read_tiles, slot, write_tiles, Entry, GatherB, ListNames};
use crate::matmul::{Fidelity, SrcRoute};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::kind_sfpu;
use crate::tensor::{
    block_ref, share_semaphore_init, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError,
    Work,
};
use tt_isa::dm::record::GatherWord;

mod exp;
mod merge;
pub mod reference;
mod roles;
mod shape;
mod share;
#[cfg(test)]
mod tests;

pub use exp::{exp_code, exp_on, ExpOn, EXP_ERROR, EXP_FLOOR};
pub use merge::{attention_bounded_divide, attention_bounded_merge};
use roles::{binary_with, block_programs, BlockOf};
pub use shape::{fits, shape, shape_of_rows, shortened};
use shape::{plan, Slots};
#[cfg(any(test, feature = "test-probes"))]
pub use share::probe_copies;
pub use share::{copies, CopyFault};
use share::{parts, reads_of, restore, shared_reads, Counts, Part, SHARED};

/// The largest `|score|` (after the scale) a caller may bring: `e^60 < 2^87`, so a sum of 2^20 of
/// them times values below `2^20` is an FP32 number, and `e^-60 > 2^-87` a normal one.
pub const MAX_SCORE: f64 = 60.0;

/// The bias of a key a row does not see, for a scale of 1/4 or more: added to `q k` before the scale.
/// Exact in every format a bias comes in (a power of two), and below the exponential's floor
/// ([`EXP_FLOOR`]) for every score.
pub const MASKED: f32 = -1024.0;
/// The least scale [`MASKED`] serves.
pub const MASKED_SCALE: f32 = 0.25;

/// How a block's keys are masked.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Bias {
    /// Every key is seen by every row.
    None,
    /// One column of the bias for every row: the one a chain's blocks name.
    One,
    /// A column a position: an item's row `r` its tile's column `r`.
    Each,
}

/// Keys, values and their bias that a chain's blocks index: a cache, or a chunk's own rows.
#[derive(Copy, Clone, Debug)]
pub struct Segment<'a> {
    pub k: &'a DramTensor,
    pub v: &'a DramTensor,
    /// Added to the scores, of the keys' dtype and a row a key: a column that every row of an item
    /// takes ([`Bias::One`]), or a column a position ([`Bias::Each`]).
    pub bias: Option<(&'a DramTensor, Bias)>,
}

/// One block of keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    pub segment: usize,
    /// Its keys, whole tiles of them: the op's `lb`, or fewer.
    pub keys: usize,
    /// `[row, col]` of the block's first key and value.
    pub k: [usize; 2],
    pub v: [usize; 2],
    /// `[row, col]` of its bias, where the segment has one: the column itself of a [`Bias::One`], the
    /// same `col % 32` in every such block of a chain, or the first of a tile of positions.
    pub bias: [usize; 2],
}

/// `g` items of one key/value head against `blocks` in order, on one unit.
#[derive(Clone, Debug)]
pub struct Chain {
    /// `[row, col]` of each item's tile row of queries, and of its result.
    pub q: Vec<[usize; 2]>,
    pub o: Vec<[usize; 2]>,
    pub blocks: Vec<Block>,
    /// Its place among the pieces of `partials`, where it writes `O` and `L` instead of `O / L`.
    pub partial: Option<usize>,
}

/// The pieces of one chain, and where its result goes.
#[derive(Clone, Debug)]
pub struct Merge {
    pub pieces: Vec<usize>,
    pub o: Vec<[usize; 2]>,
}

/// Most pieces of a chain that [`attention_bounded_merge`] adds one after another; more are laid side
/// by side ([`Partials::Beside`]) and accumulated in `Dst`.
pub const MERGED_IN_TURN: usize = 4;

/// Where the chains' pieces leave their `[O | L]`.
#[derive(Clone, Copy, Debug)]
pub enum Partials<'a> {
    /// A piece's item a tile row, [`partial_cols`] wide: [`attention_bounded_merge`]'s.
    Rows(&'a DramTensor),
    /// Tile `j` of a chain's item a tile row, the chain's `pieces` side by side in it: a reduction's
    /// terms (`Session::reduce_partials`), whose sums [`attention_bounded_divide`] takes.
    Beside(&'a DramTensor, usize),
}

impl<'a> Partials<'a> {
    fn tensor(self) -> &'a DramTensor {
        match self {
            Partials::Rows(t) | Partials::Beside(t, _) => t,
        }
    }

    /// Whether piece `piece` of chains of `g` items has its place.
    fn holds(self, piece: usize, g: usize, dv: usize) -> bool {
        let t = self.tensor();
        t.elem == Elem::F32
            && match self {
                Partials::Rows(t) => t.cols == partial_cols(dv) && (piece + 1) * g * 32 <= t.rows,
                Partials::Beside(t, n) => {
                    n > 0 && t.cols == n * 32 && (piece / n + 1) * g * partial_cols(dv) <= t.rows
                }
            }
    }

    /// Item `i`'s `O` (from slot `o`) and `L` (`l`) written as piece `piece`'s.
    fn writes(self, [piece, i, g]: [usize; 3], dvt: usize, [o, l]: [u32; 2]) -> Result<Vec<Entry>> {
        let mut writes = Vec::new();
        match self {
            Partials::Rows(t) => {
                let row = (piece * g + i) * 32;
                writes.extend(write_row(t, [row, 0], dvt, o)?);
                writes.extend(write_row(t, [row, dvt * 32], 1, l)?);
            }
            Partials::Beside(t, n) => {
                let row = (piece / n * g + i) * (dvt + 1);
                let slots = (0..dvt).map(|j| slot(o, j)).chain([l]);
                for (j, slot) in slots.enumerate() {
                    let at = [(row + j) * 32, piece % n * 32];
                    writes.extend(write_row(t, at, 1, slot)?);
                }
            }
        }
        Ok(writes)
    }
}

/// Columns a piece's item takes in `partials`: `O`, then `L`'s tile.
pub fn partial_cols(dv: usize) -> usize {
    dv + 32
}

fn error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("bounded attention: {what}"))
}

/// A job's gather lists, by which `session::linked_groups` cuts a chain's blocks into lists: as many as the
/// fullest unit's entries leave room for. The first block reads the queries too, and by the widest
/// block a list would hold a third as many.
pub(crate) const GATHER: &str = "bounded attention gather";

/// A job of `kernels` in order, the first after `gather` and the last before `writes`.
fn job(gather: Vec<Entry>, kernels: Vec<Step>, writes: Vec<Entry>) -> Job {
    let lists = ListNames {
        reads: GATHER,
        writes: "bounded attention scatter",
    };
    let mut job = Job::new();
    push_block(&mut job, lists, gather, kernels.into_iter(), writes);
    share_semaphore_init(&mut job);
    job
}

/// `n` tiles of a tile row of `t` from `at`, read to consecutive FP32 slots from `to`.
fn read_row(t: &DramTensor, at: [usize; 2], n: usize, to: u32) -> Result<[Entry; 3]> {
    read_tiles(t, at, [32, n * 32], to, "a tile row")
}

/// Consecutive FP32 slots from `from` written to `n` tiles of a tile row of `t` from `at`.
fn write_row(t: &DramTensor, at: [usize; 2], n: usize, from: u32) -> Result<[Entry; 3]> {
    write_tiles(t, at, [32, n * 32], from, "a tile row")
}

/// The constant tiles every chain reads, in GDDR ([`fixed_columns`], and ones in the keys' and values'
/// dtype): made in L1 instead by each unit's mover, a datum at a time, they held its reads up 30 us an
/// op, of a decode step's 66-110 (card 0, `1798056599`).
#[derive(Clone, Copy, Debug)]
pub struct Fixed<'a> {
    pub columns: &'a DramTensor,
    pub ones: &'a DramTensor,
}

/// Tiles of [`fixed_columns`].
const FIXED_TILES: usize = 33;

/// [`Fixed::columns`], row-major, and its dims: tile `c < 32` holds ones in its column `c`, the last is
/// the identity.
pub fn fixed_columns() -> (Vec<f32>, [usize; 2]) {
    let mut v = vec![0.0; 32 * 32 * FIXED_TILES];
    for (row, v) in v.chunks_mut(32 * FIXED_TILES).enumerate() {
        (0..32).for_each(|c| v[32 * c + c] = 1.0);
        v[32 * (FIXED_TILES - 1) + row] = 1.0;
    }
    (v, [32, 32 * FIXED_TILES])
}

/// Ops of this process by the role that exponentiates: what a gate reads to know which one did.
static OPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub fn ops_on(on: ExpOn) -> u64 {
    OPS[on as usize].load(std::sync::atomic::Ordering::Relaxed)
}

/// The kernels of a chain: one a block, and its quotient's unless its sums are a piece's.
fn kernels_of(chain: &Chain) -> usize {
    chain.blocks.len() + usize::from(chain.partial.is_none())
}

/// The half each kernel of each chain takes. A unit's next chain starts in the one its last chain
/// ended in, which ends the ownership region between them: its queries replace the last one's in
/// place.
fn halves_of(chains: &[Chain], units: usize, pipelined: bool) -> Vec<Vec<usize>> {
    let mut halves: Vec<Vec<usize>> = Vec::with_capacity(chains.len());
    for (n, chain) in chains.iter().enumerate() {
        let start = match n.checked_sub(units) {
            Some(before) => *halves[before].last().expect("a chain has blocks"),
            None => 0,
        };
        let half = |i| if pipelined { (start + i) % 2 } else { 0 };
        halves.push((0..kernels_of(chain)).map(half).collect());
    }
    halves
}

/// `chains` with as many kernels each: a shorter chain's longest block cut in two until it has as
/// many as the longest. Its sums are the same, added in the same order. `None` where a chain has no
/// block left to cut.
fn even(chains: &[Chain]) -> Option<Vec<Chain>> {
    let most = chains.iter().map(kernels_of).max()?;
    let mut out = chains.to_vec();
    for chain in &mut out {
        while kernels_of(chain) < most {
            let longest = chain.blocks.iter().map(|b| b.keys).max()?;
            let at = chain.blocks.iter().position(|b| b.keys == longest)?;
            let first = longest / 64 * 32;
            if first == 0 {
                return None;
            }
            let mut rest = chain.blocks[at];
            chain.blocks[at].keys = first;
            rest.keys -= first;
            for from in [&mut rest.k, &mut rest.v, &mut rest.bias] {
                from[0] += first;
            }
            chain.blocks.insert(at + 1, rest);
        }
    }
    Some(out)
}

/// Whether the tile row of `width` columns at `at` lies on whole tiles of `[rows, cols]`.
fn tile_row([r, c]: [usize; 2], width: usize, [rows, cols]: [usize; 2]) -> bool {
    r % 32 == 0 && c % 32 == 0 && r + 32 <= rows && c + width <= cols
}

/// What [`attention_bounded`] is asked for: each of `chains`' items over its blocks of `segments`.
#[derive(Clone, Copy)]
pub struct Bounded<'a> {
    pub q: &'a DramTensor,
    pub segments: &'a [Segment<'a>],
    pub chains: &'a [Chain],
    pub fixed: Fixed<'a>,
    /// Where the chains that are pieces ([`Chain::partial`]) leave their sums.
    pub partials: Option<Partials<'a>>,
    /// `[d, lb, dv]`: the width of the queries, the most keys of a block, the width of the values.
    pub dims: [usize; 3],
    pub out_dims: [usize; 2],
    pub scale: f32,
    pub fidelity: Fidelity,
}

/// The units a bounded attention runs on, and how.
#[derive(Clone, Copy)]
pub struct Spread<'a> {
    pub units: usize,
    /// Whether a block's reads overlap the one before it, each in its own half of the slots.
    pub pipelined: bool,
    /// The units' tiles, where they may take one another's reads; none where they may not.
    pub tiles: &'a [(u8, u8)],
    pub on: ExpOn,
}

fn bias_of(s: &Segment<'_>) -> Bias {
    s.bias.map_or(Bias::None, |(_, by)| by)
}

/// `softmax((q K^T + bias) scale) V` for each chain's items over its blocks, in F32 at its `o` of `out_dims`: see
/// the module's documentation, and [`MAX_SCORE`] for what the caller answers for.
pub fn attention_bounded(
    alloc: &mut DramAlloc,
    asked: &Bounded<'_>,
    spread: &Spread<'_>,
) -> Result<Work> {
    let &Bounded {
        q,
        segments,
        fixed,
        partials,
        ..
    } = asked;
    let (route, g) = check(asked)?;
    let tiles = asked.dims.map(|x| x / 32);
    let at = plan(tiles, g, route.b_slot()).expect("checked by `fits`");
    let b_format = kv_format(route).map_err(error)?;
    OPS[spread.on as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let divide = divide(g * tiles[2], tiles[2], &at)?;
    let out = DramTensor::alloc(alloc, asked.out_dims[0], asked.out_dims[1])?;
    let units = spread.units.max(1);
    let sharing = Sharing::of(asked, spread, units);
    let mut jobs = ChainJobs {
        asked,
        spread,
        out: &out,
        at: &at,
        tiles,
        g,
        route,
        b_format,
        unread: q.tensor_ref().encode(),
        divide,
        kernels: std::collections::HashMap::new(),
        counts: vec![Counts::default(); sharing.parts.len()],
        sharing: &sharing,
    };
    let lists = (0..sharing.chains.len())
        .map(|n| Ok(vec![jobs.chain(n, n % units)?]))
        .collect::<Result<Vec<Vec<Job>>>>()?;
    let mut reads = vec![q, fixed.columns, fixed.ones];
    for s in segments {
        reads.extend([s.k, s.v]);
        reads.extend(s.bias.map(|(b, _)| b));
    }
    let desc = crate::graph::OpDesc::new(
        "attention_bounded",
        reads,
        std::iter::once(&out).chain(partials.map(Partials::tensor)),
    );
    Ok(Work {
        jobs: in_rounds(lists, units),
        out,
        desc,
    })
}

/// Whether [`attention_bounded`] can run what is asked: how its keys and values reach the FPU, and a
/// chain's items.
fn check(asked: &Bounded<'_>) -> Result<(SrcRoute, usize)> {
    let &Bounded {
        q,
        segments,
        chains,
        fixed,
        partials,
        dims: [d, lb, dv],
        out_dims,
        scale,
        ..
    } = asked;
    q.expect("a bounded attention's queries", Elem::F32)?;
    let kv = segments.first().ok_or_else(|| error("no keys"))?.k.elem;
    let route = kv_route(kv).ok_or_else(|| error(format!("keys and values of {kv:?}")))?;
    for s in segments {
        s.k.expect("a bounded attention's keys", kv)?;
        s.v.expect("a bounded attention's values", kv)?;
        if let Some((b, by)) = s.bias {
            b.expect("a bounded attention's bias", kv)?;
            if scale < MASKED_SCALE {
                return Err(error(format!("a mask at a scale of {scale}")));
            }
            if by == Bias::None {
                return Err(error("a bias of no columns"));
            }
        }
    }
    fixed.columns.expect("the constant columns", Elem::F32)?;
    fixed.ones.expect("the constant ones", kv)?;
    let dims = [fixed.columns, fixed.ones].map(|t| [t.rows, t.cols]);
    if dims != [[32, 32 * FIXED_TILES], [32, 32]] {
        return Err(error(format!("constants of {dims:?}")));
    }
    let g = chains.first().map_or(0, |c| c.q.len());
    if !fits([d, lb, dv], g, kv) || !(scale.is_normal() && scale > 0.0) {
        return Err(error(format!(
            "{} chains of {g} items of {d} over blocks of {lb} keys, values of {dv}, scale {scale}, \
             in an arena that ends at {:#x}",
            chains.len(),
            crate::l1::arena().end,
        )));
    }
    let mut written: Vec<[usize; 2]> = Vec::new();
    for c in chains {
        let state = c
            .partial
            .is_none_or(|i| partials.is_some_and(|p| p.holds(i, g, dv)));
        let whole = c.q.len() == g
            && c.o.len() == g
            && !c.blocks.is_empty()
            && c.blocks.iter().all(|b| {
                b.segment < segments.len() && b.keys > 0 && b.keys % 32 == 0 && b.keys <= lb
            })
            && c.q.iter().all(|&r| tile_row(r, d, [q.rows, q.cols]))
            && c.o.iter().all(|&r| tile_row(r, dv, out_dims));
        if !(state && whole) {
            return Err(error(format!("chain {c:?}")));
        }
        if c.partial.is_none() {
            written.extend(&c.o);
        }
    }
    written.sort_unstable();
    if written
        .windows(2)
        .any(|w| w[0][0] == w[1][0] && w[1][1] < w[0][1] + dv)
    {
        return Err(error("two items' results overlap"));
    }
    Ok((route, g))
}

/// `O / L` of `n` tiles, a row of `dvt`, into the slots `P` leaves.
fn divide(n: usize, dvt: usize, at: &Slots) -> Result<Step> {
    let mut step = binary_with(
        kind_sfpu::DIV,
        n,
        [at.o, at.l, at.p],
        Some(dvt),
        // Each block leaves these two at the zero they start from.
        Some(sk::SfpuSemaphores {
            unpacked: at.stored,
            computed: at.sems.ready,
            free: at.quotient_free,
        }),
    )?;
    if let Step::Kernel { init, .. } = &mut step {
        init.clone_from(&at.init);
    }
    Ok(step)
}

/// Which units take one another's reads, and the chains as that needs them.
struct Sharing<'a> {
    chains: std::borrow::Cow<'a, [Chain]>,
    /// The half each kernel of each chain takes ([`halves_of`]).
    halves: Vec<Vec<usize>>,
    /// A unit's part in it.
    parts: Vec<Part>,
    /// Whether every one-column bias of the op reads columns of one tile.
    one_tile: bool,
}

impl<'a> Sharing<'a> {
    /// Units that share are one linked op, whose jobs are all of as many kernels
    /// (`session::linked_groups`): chains that are not are cut so, or nobody shares.
    fn of(asked: &Bounded<'a>, spread: &Spread<'_>, units: usize) -> Self {
        let Bounded {
            chains, segments, ..
        } = *asked;
        let blocks = chains.iter().flat_map(|c| &c.blocks);
        let mut masks = blocks.filter(|b| bias_of(&segments[b.segment]) == Bias::One);
        let first = masks.next().map(bias_tile);
        let one_tile = masks.all(|b| Some(bias_tile(b)) == first);
        let of_chains = |chains: &[Chain]| {
            let halves = halves_of(chains, units, spread.pipelined);
            let column = |b: &Block| with_keys(one_tile, segments, b);
            let reads = reads_of(chains, &halves, units, column);
            let parts = parts(&reads, spread.tiles, SHARED);
            (halves, parts)
        };
        let (halves, parts) = of_chains(chains);
        let mut sharing = Sharing {
            chains: chains.into(),
            halves,
            parts,
            one_tile,
        };
        if sharing.parts.iter().any(|p| *p != Part::Alone) {
            match even(chains) {
                Some(cut) => {
                    (sharing.halves, sharing.parts) = of_chains(&cut);
                    sharing.chains = cut.into();
                }
                None => sharing.parts.fill(Part::Alone),
            }
        }
        sharing
    }
}

/// The first column of the tile a block's bias lies in.
fn bias_tile(b: &Block) -> usize {
    b.bias[1] / 32 * 32
}

/// The bias's tile where every row takes one column of it: read, and shared, with the keys it
/// lies behind. One laid by column is on one GDDR channel, whoever reads it. Where
/// chains take columns of different tiles it is each unit's own, or fewer would share the keys.
fn with_keys(one_tile: bool, segments: &[Segment<'_>], b: &Block) -> Option<[usize; 2]> {
    let one = one_tile && bias_of(&segments[b.segment]) == Bias::One;
    one.then(|| [b.bias[0], bias_tile(b)])
}

/// What the jobs of a bounded attention's chains are made from.
struct ChainJobs<'a> {
    asked: &'a Bounded<'a>,
    spread: &'a Spread<'a>,
    sharing: &'a Sharing<'a>,
    out: &'a DramTensor,
    at: &'a Slots,
    /// [`Bounded::dims`] in tiles.
    tiles: [usize; 3],
    g: usize,
    route: SrcRoute,
    b_format: GatherWord,
    /// The queries' reference, which a gather names as its resident `A` and never reads.
    unread: [[u32; 8]; 2],
    divide: Step,
    /// The blocks' kernels so far, by their keys, whether first, their bias and their half.
    kernels: std::collections::HashMap<(usize, bool, Bias, usize), Step>,
    /// What each unit has shared so far.
    counts: Vec<Counts>,
}

impl ChainJobs<'_> {
    /// Chain `n`'s job, on `unit`. One job a chain: a linked op's job is cut into lists by itself, and only
    /// blocks of one list overlap.
    fn chain(&mut self, n: usize, unit: usize) -> Result<Job> {
        let sharing = self.sharing;
        let (chain, nb) = (&sharing.chains[n], sharing.chains[n].blocks.len());
        let mut whole: Job = Vec::with_capacity(3 * (nb + 1));
        // The column of its tile that every one-column bias of the chain is.
        let one = |b: &&Block| bias_of(&self.asked.segments[b.segment]) == Bias::One;
        let mut cols = chain.blocks.iter().filter(one).map(|b| b.bias[1] % 32);
        let col = cols.next().unwrap_or(0);
        if cols.any(|c| c != col) {
            return Err(error("a chain's blocks masked by different columns"));
        }
        for (b, block) in chain.blocks.iter().enumerate() {
            let half = sharing.halves[n][b];
            let mut reads = match b {
                0 => self.first_reads(chain, col)?,
                _ => Vec::new(),
            };
            reads.extend(self.block_reads(block, unit, half)?);
            let bias = bias_of(&self.asked.segments[block.segment]);
            let mut steps = vec![self.kernel(block.keys / 32, b == 0, bias, half)?];
            let mut writes = Vec::new();
            if b + 1 == nb {
                match (chain.partial, self.asked.partials) {
                    (Some(piece), Some(p)) => writes = self.write_sums(piece, p)?,
                    _ => {
                        let pipelined = self.spread.pipelined;
                        let half = pipelined.then_some(sharing.halves[n][nb] as u8);
                        steps.push(self.divide.clone().in_half(half));
                        let dvt = self.tiles[2];
                        for (i, &r) in chain.o.iter().enumerate() {
                            let from = slot(self.at.p, i * dvt);
                            writes.extend(write_row(self.out, r, dvt, from)?);
                        }
                    }
                }
                let last = n + self.spread.units.max(1) >= sharing.chains.len();
                if last && sharing.parts[unit] != Part::Alone {
                    writes.extend(restore(self.spread.tiles[unit], self.counts[unit]));
                }
            }
            whole.extend(job(reads, steps, writes));
        }
        share_semaphore_init(&mut whole);
        Ok(whole)
    }

    /// `B`'s `[n, m]` tiles from `t` at `from`, read to `slot`; `A` is resident, so its
    /// reference is never read.
    fn gather(
        &self,
        t: &DramTensor,
        from: [usize; 2],
        [n, m]: [usize; 2],
        slot: u32,
    ) -> Result<[Entry; 5]> {
        // A bias's one tile of columns may be ragged.
        let extent = [n * 32, (m * 32).min(t.cols.saturating_sub(from[1]))];
        let r = block_ref(t, from, extent, "a block's keys, values or bias")?.encode();
        let b = GatherB {
            a: self.at.q,
            b: slot,
            inner: n,
            cols: m,
            word: self.b_format,
        };
        Ok(b.record(self.unread, r))
    }

    /// What a chain reads once: the constant tiles, `col` the bias's column, and its queries.
    fn first_reads(&self, chain: &Chain, col: usize) -> Result<Vec<Entry>> {
        let (fixed, at, kt) = (self.asked.fixed, self.at, self.tiles[0]);
        let column = |c: usize, slot| read_row(fixed.columns, [0, 32 * c], 1, slot);
        let mut reads = Vec::new();
        reads.extend(column(col, at.first)?);
        let segments = self.asked.segments;
        if segments.iter().any(|s| bias_of(s) == Bias::Each) {
            reads.extend(column(FIXED_TILES - 1, at.eye)?);
        }
        reads.extend(self.gather(fixed.ones, [0, 0], [1, 1], at.ones_b)?);
        for (i, &r) in chain.q.iter().enumerate() {
            reads.extend(read_row(self.asked.q, r, kt, slot(at.q, i * kt))?);
        }
        Ok(reads)
    }

    /// The block's keys, values and bias, read by `unit` into half `half` or taken from the unit that does.
    fn block_reads(&mut self, block: &Block, unit: usize, half: usize) -> Result<Vec<Entry>> {
        let s = &self.asked.segments[block.segment];
        let ([kt, _, dvt], nt, at) = (self.tiles, block.keys / 32, self.at);
        let bytes = |t: usize| (t * nt) as u32 * self.route.b_slot();
        let (mut own, mut keyed) = (Vec::new(), Vec::new());
        let with_keys = with_keys(self.sharing.one_tile, self.asked.segments, block).is_some();
        if let Some((bias, _)) = s.bias {
            let to = if with_keys { &mut keyed } else { &mut own };
            let from = [block.bias[0], bias_tile(block)];
            to.extend(self.gather(bias, from, [nt, 1], at.k[half] + bytes(kt))?);
        }
        keyed.extend(self.gather(s.k, block.k, [nt, kt], at.k[half])?);
        keyed.extend(self.gather(s.v, block.v, [nt, dvt], at.v[half])?);
        let slots = [
            (at.k[half], bytes(kt + usize::from(with_keys))),
            (at.v[half], bytes(dvt)),
        ];
        let (part, count) = (&self.sharing.parts[unit], &mut self.counts[unit]);
        Ok(shared_reads(part, count, half, own, keyed, &slots))
    }

    /// The kernel of a block of `keys` tiles of keys, the same for every chain's.
    fn kernel(&mut self, keys: usize, first: bool, bias: Bias, half: usize) -> Result<Step> {
        if let Some(k) = self.kernels.get(&(keys, first, bias, half)) {
            return Ok(Step::clone(k));
        }
        let block = BlockOf {
            tiles: self.tiles,
            g: self.g,
            route: self.route,
            keys,
            half,
            first,
            bias,
            fidelity: self.asked.fidelity,
            on: self.spread.on,
            scale: self.asked.scale.into(),
        };
        let programs = block_programs(block, self.at)?;
        let half_of = self.spread.pipelined.then_some(half as u8);
        let step = Step::kernel(programs, self.at.init.clone(), half_of);
        self.kernels.insert((keys, first, bias, half), step.clone());
        Ok(step)
    }

    /// Each item's `O` and `L` where piece `piece` leaves them.
    fn write_sums(&self, piece: usize, to: Partials<'_>) -> Result<Vec<Entry>> {
        let ([_, _, dvt], g) = (self.tiles, self.g);
        let mut writes = Vec::new();
        for i in 0..g {
            let from = [slot(self.at.o, i * dvt), slot(self.at.l, i)];
            writes.extend(to.writes([piece, i, g], dvt, from)?);
        }
        Ok(writes)
    }
}

/// How `blocks` keys' blocks are cut into `pieces` contiguous runs, the longer first.
pub fn cut(blocks: usize, pieces: usize) -> Vec<std::ops::Range<usize>> {
    let (each, more) = (blocks / pieces, blocks % pieces);
    let mut at = 0;
    (0..pieces)
        .map(|p| {
            let start = at;
            at += each + usize::from(p < more);
            start..at
        })
        .collect()
}
