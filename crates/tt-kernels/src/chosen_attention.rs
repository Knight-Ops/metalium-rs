//! Attention of a prompt chunk's rows, each over the keys it chose itself, as one op
//! ([`attention_chosen`]; [ADR 0009](../../../docs/adr/0009-sparse-attention-gathers-its-chosen-keys.md)).
//! What a sparse attention's row costs is what it reads: `k` keys of the cache, whatever the
//! cache's length.
//!
//! The caches are laid by block ([`crate::block_cache`]): a chosen block of a head is one read.
//!
//! **A job is one position**: for each key/value head in turn,
//!
//! 1. its queries' rows (`per` query heads share the head's keys: `per` rows of `Q`), into L1;
//! 2. for each run of up to `nt` key tiles: its chosen blocks read whole, side by side they are
//!    `32 nt` row-major rows of `d` columns, tileized on the core
//!    ([`crate::block_cache::tile_step`]); `S = q K^T`; the
//!    scores scaled and those not attended filled with `-inf`;
//! 3. over all the row's scores, which lie in L1 together: the maximum, `exp(s - max)`, the sum;
//! 4. for each run again: its blocks of values, tileized; `O += P V`;
//! 5. `O / sum`, written.
//!
//! One softmax over the whole row, not a running one a block ([`crate::attention::Softmax::Online`]):
//! a chosen row is short enough to hold, and the running one costs ten kernels a block.
//!
//! B's reads are spread over the steps between two tileizes ([`spread`]), since a step's reads run
//! while the step before computes.

use std::sync::Arc;

use tt_isa::dm::{op, record, TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use crate::block_cache::{blocks_fit, read_blocks, sizes, tile_step, TILE_VALUES};
use crate::matmul::{self, Fidelity, LiveRows, OutputTile, Staging};
use crate::memo::{Keep, KeptPrograms, Scalar};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce::{self, ReduceOp};
use crate::sfpu::Scope;
use crate::tensor::{DramAlloc, DramTensor, Elem, Result, Step, TensorError, Work};

/// Most key tiles a run of blocks makes: what one product takes at a time.
const RUN_TILES: usize = 8;

/// Chosen blocks one `SELECT_ROWS` reads: few enough that a run's reads spread over the steps
/// before its tileize.
const BLOCKS_A_READ: usize = 16;

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("attention over chosen keys: {what}"))
}

/// What [`attention_chosen`] computes over, beside its tensors.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Shape {
    /// Key/value heads, and query heads of each.
    pub kv: usize,
    pub per: usize,
    /// Positions a block, and columns a head: `block d = 1,024`.
    pub block: usize,
    pub d: usize,
    pub scale: f32,
}

/// A job's slots in the data arena.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct Slots {
    /// Two halves of a run's blocks as read: `nt` tiles' rows each. One, where two do not fit.
    raw: [u64; 2],
    /// The run's keys or values as tiles, `kv_slot` apart.
    tiles: u64,
    /// The row's scores, then its exponentials.
    s: u64,
    mask: u64,
    q: u64,
    max: u64,
    sum: u64,
    /// The result so far, and a run's part of it.
    o: u64,
    x: u64,
    /// The row's ids: 16 index tiles' one row each to two kilobytes.
    ids: u64,
    /// The queries' rows, for this job and the next one of its unit: NC reads one job's while B
    /// reads the next's.
    rows: [u64; 2],
    /// Bytes from the arena's base to the last slot's end.
    bytes: u64,
}

/// Index tiles whose one row each share a window of [`IDS_WINDOW`] bytes: a face row is 64 bytes
/// and the two of a tile row 1,024 apart.
const IDS_A_WINDOW: usize = 16;
const IDS_WINDOW: u64 = 2048;

fn plan_slots([dt, kt, nt]: [usize; 3], ids: usize, kv: Elem, halves: usize) -> Option<Slots> {
    let route = crate::attention::kv_route(kv)?;
    let arena = crate::l1::arena();
    let mut at = arena.base;
    let mut take = |bytes: u64| {
        let here = at;
        at += bytes.next_multiple_of(tt_isa::dram::ALIGN);
        here
    };
    let datum = if kv == Elem::BF16 { 2 } else { 4 };
    // One alignment unit more, so that the first datum lies `TILE_DATA` past one, as a slot's.
    let raw_bytes = (nt * dt * TILE_VALUES * datum) as u64 + tt_isa::dram::ALIGN;
    let raw0 = take(raw_bytes) + TILE_DATA;
    let raw1 = if halves == 2 {
        take(raw_bytes) + TILE_DATA
    } else {
        raw0
    };
    let tiles = take((nt * dt) as u64 * route.b_slot());
    let s = take(kt as u64 * TILE_SLOT);
    let mask = take(nt as u64 * TILE_SLOT);
    let q = take(dt as u64 * TILE_SLOT);
    let max = take(TILE_SLOT);
    let sum = take(TILE_SLOT);
    let o = take(dt as u64 * TILE_SLOT);
    let x = take(dt as u64 * TILE_SLOT);
    let ids = take(ids.div_ceil(32).div_ceil(IDS_A_WINDOW) as u64 * IDS_WINDOW + TILE_DATA);
    let rows = [0; 2].map(|_| take(IDS_WINDOW + TILE_DATA));
    (at <= arena.end).then_some(Slots {
        raw: [raw0, raw1],
        tiles,
        s,
        mask,
        q,
        max,
        sum,
        o,
        x,
        ids,
        rows,
        bytes: at - arena.base,
    })
}

/// The widest run (key tiles, at most [`RUN_TILES`]) a job over `kt` key tiles of `dt`-tile heads
/// takes, and its slots: two halves of blocks as read where they fit, else one.
fn plan(dt: usize, kt: usize, ids: usize, kv: Elem) -> Option<(usize, usize, Slots)> {
    (1..=RUN_TILES.min(kt)).rev().find_map(|nt| {
        [2, 1]
            .into_iter()
            .find_map(|halves| plan_slots([dt, kt, nt], ids, kv, halves).map(|s| (nt, halves, s)))
    })
}

/// Whether [`attention_chosen`] takes `ids` chosen blocks a row in this shape.
pub fn fits(x: &Shape, ids: usize, kv: Elem) -> bool {
    x.kv > 0
        && x.per > 0
        && 16 % x.per == 0
        && x.kv * x.per <= 32
        && blocks_fit(x.block, x.d)
        && ids > 0
        && (ids * x.block) % 32 == 0
        && plan(x.d / 32, ids * x.block / 32, ids, kv).is_some()
}

/// A head's kernels, in the order they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// Run `b`'s blocks as read, made tiles: keys, or values.
    Tile {
        values: bool,
        b: usize,
    },
    /// Run `b`'s scores masked: its mask rows are read before it.
    Mask {
        b: usize,
    },
    /// A run's scores: what reads the queries.
    Score,
    Other,
}

/// What decides the kernels of a head: they name only L1 addresses.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct HeadOf {
    /// [`Shape::d`] and [`Shape::per`].
    d: usize,
    per: usize,
    /// Tiles of the row's keys, and of a run's.
    kt: usize,
    nt: usize,
    at: Slots,
    kv: Elem,
    fidelity: Fidelity,
    halves: usize,
    scale: Scalar,
}

/// The kernels of one head.
fn kernels(head: HeadOf) -> Result<Arc<Vec<(Part, Step)>>> {
    static KEPT: KeptPrograms<HeadOf, Arc<Vec<(Part, Step)>>> =
        KeptPrograms::new("chosen attention kernels");
    KEPT.get_or_try_build(head, (), |keep, head, ()| build(keep, head).map(Arc::new))
}

fn build(keep: &Keep, head: &HeadOf) -> Result<Vec<(Part, Step)>> {
    let &HeadOf {
        d,
        per,
        kt,
        nt,
        ref at,
        kv,
        fidelity,
        halves,
        scale,
    } = head;
    let route =
        crate::attention::kv_route(kv).ok_or_else(|| shape_error(format!("{kv:?} keys")))?;
    let dt = d / 32;
    let datum = if kv == Elem::BF16 { 2 } else { 4 };
    let pitch = d * datum;
    let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
    let tile = |n: usize| at.tiles + n as u64 * route.b_slot();
    let live = LiveRows::for_rows(per);
    let rows = per as u32;
    let live_rows = Scope::rows(rows);
    crate::l1::note_planned_top(crate::l1::arena().base + at.bytes);
    let product = |outputs: Vec<OutputTile>, shape: [usize; 3], transposed: bool| {
        let layout =
            matmul::plan_layout_in(shape, L1Format::Fp32, Staging::Slots).map_err(shape_error)?;
        let (roles, _) = matmul::matmul_kernel_with(
            &outputs,
            layout.sems,
            route.src_formats(),
            fidelity,
            false,
            matmul::KernelForm {
                b_transposed: transposed,
                live,
                ..matmul::KernelForm::PLAIN
            },
        );
        Ok::<_, TensorError>(Step::kernel(keep.plain(roles), layout.init, None))
    };
    let each_over = |scope: Scope,
                     kind: u32,
                     scalars: [f32; 2],
                     bcast: Broadcast,
                     n: usize,
                     [a, b, out]: [u64; 3]| {
        let (operands, code) = crate::sfpu::ops::code_over(kind, scalars, bcast, scope)
            .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(n, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            a_at: a,
            b_at: Some(b),
            b_once: bcast == Broadcast::Col,
            b_per: None,
            out_at: out,
            ..planned
        };
        let programs = keep.programs(sk::roles_code(&layout, operands, &code));
        Ok::<_, TensorError>(Step::kernel(programs, layout.init, None))
    };
    let each =
        |kind: u32, scalars: [f32; 2], bcast: Broadcast, n: usize, a: u64, b: u64, out: u64| {
            each_over(live_rows, kind, scalars, bcast, n, [a, b, out])
        };
    let over_row = |reduction: ReduceOp, clamp: f32, out: u64| {
        let planned = reduce::plan_layout(1, kt).map_err(shape_error)?;
        let layout = reduce::Layout {
            in_at: at.s,
            out_at: out,
            ..planned
        };
        let (inputs, mut fin) = reduce::math_programs_rows(reduction, kt, 32, rows);
        fin.extend(
            crate::sfpu::ops::exact_in_place(
                kind_sfpu::CLAMP_MIN,
                [clamp, 0.0],
                sk::OUT_ROW,
                live_rows,
            )
            .ok_or_else(|| shape_error("a reduction's clamp is no exact kind"))?,
        );
        let programs = keep.programs(reduce::roles_code(&layout, &inputs, &fin));
        Ok::<_, TensorError>(Step::kernel(programs, layout.init, None))
    };
    let runs: Vec<(usize, usize)> = (0..kt.div_ceil(nt))
        .map(|b| (b * nt, nt.min(kt - b * nt)))
        .collect();
    let half = |values: bool, b: usize| at.raw[(b + usize::from(values) * runs.len()) % halves];
    // Tile `(r, c)` of the run as read.
    let from = |raw: u64, r: usize, c: usize| raw + (r * 32 * pitch + c * 32 * datum) as u64;
    let mut out = Vec::new();
    for (b, &(first, n)) in runs.iter().enumerate() {
        // `K`'s tile `(r, c)` where a product reads `K^T`'s `(c, r)`, the unpacker transposing it.
        let blocks: Vec<u64> = (0..dt)
            .flat_map(|c| (0..n).map(move |r| (r, c)))
            .map(|(r, c)| from(half(false, b), r, c))
            .collect();
        out.push((
            Part::Tile { values: false, b },
            tile_step(&blocks, pitch as u32, at.tiles, kv)?,
        ));
        let outputs = (0..n)
            .map(|j| OutputTile {
                pairs: (0..dt).map(|c| (slot(at.q, c), tile(c * n + j))).collect(),
                out: slot(at.s, first + j) + TILE_DATA,
            })
            .collect();
        out.push((Part::Score, product(outputs, [1, dt, n], true)?));
        let s = slot(at.s, first);
        out.push((
            Part::Mask { b },
            each(
                kind_sfpu::SCALE_MASK_FILL,
                [scale.get(), f32::NEG_INFINITY],
                Broadcast::Row,
                n,
                s,
                at.mask,
                s,
            )?,
        ));
    }
    out.push((Part::Other, over_row(ReduceOp::Max, -f32::MAX, at.max)?));
    out.push((
        Part::Other,
        each_over(
            live_rows.nonpositive_exponents(),
            kind_sfpu::SUB_EXP,
            [0.0; 2],
            Broadcast::Col,
            kt,
            [at.s, at.max, at.s],
        )?,
    ));
    out.push((
        Part::Other,
        over_row(ReduceOp::Sum, f32::MIN_POSITIVE, at.sum)?,
    ));
    for (b, &(first, n)) in runs.iter().enumerate() {
        let blocks: Vec<u64> = (0..n)
            .flat_map(|r| (0..dt).map(move |c| (r, c)))
            .map(|(r, c)| from(half(true, b), r, c))
            .collect();
        out.push((
            Part::Tile { values: true, b },
            tile_step(&blocks, pitch as u32, at.tiles, kv)?,
        ));
        let to = if b == 0 { at.o } else { at.x };
        let outputs = (0..dt)
            .map(|c| OutputTile {
                pairs: (0..n)
                    .map(|r| (slot(at.s, first + r), tile(r * dt + c)))
                    .collect(),
                out: slot(to, c) + TILE_DATA,
            })
            .collect();
        out.push((Part::Other, product(outputs, [1, n, dt], false)?));
        if b > 0 {
            out.push((
                Part::Other,
                each(
                    crate::kind::ADD,
                    [0.0; 2],
                    Broadcast::None,
                    dt,
                    at.o,
                    at.x,
                    at.o,
                )?,
            ));
        }
    }
    out.push((
        Part::Other,
        each(
            kind_sfpu::DIV,
            [0.0; 2],
            Broadcast::Col,
            dt,
            at.o,
            at.sum,
            at.o,
        )?,
    ));
    Ok(out)
}

/// Where the `pieces` parts of a run's reads go, among the steps' gather lists: evenly over
/// `earliest..=tile`, in order. A step's gather runs while the step before it computes, so the
/// earliest is two past the last step that reads the slots they land in.
fn spread(earliest: usize, tile: usize, pieces: usize) -> impl Iterator<Item = usize> {
    let steps = tile + 1 - earliest.min(tile);
    (0..pieces).map(move |p| tile + 1 - steps + p * steps / pieces)
}

/// The tensors of [`attention_chosen`].
#[derive(Clone, Copy)]
pub struct Operands<'a> {
    /// `[heads t, d]` F32, head by head: query head `g` of key/value head `h` at position `p` is row
    /// `(h per + g) t + p`.
    pub q: &'a DramTensor,
    /// The caches, laid by block ([`crate::block_cache`]), F32 or BF16.
    pub k: &'a DramTensor,
    pub v: &'a DramTensor,
    /// `[t, n]` I32: the blocks each position attends.
    pub ids: &'a DramTensor,
    /// `[t, n block]` Bool: those blocks' positions it does not (a block named twice, one past the
    /// end, the positions of its own block after it).
    pub skip: &'a DramTensor,
    /// `[t, heads]` I32: each position's rows of `q`, `p + head t`, which are the result's too.
    pub rows: &'a DramTensor,
}

/// `softmax(q K_p^T scale, masked) V_p` of every position `p` over the blocks `ids`' row `p` names,
/// as one op, laid as `q` is. An id past the cache is B's `DOMAIN`. `units` are the units its jobs
/// are dealt over, in turn.
///
/// The performance contract's (ADR 0008): a row's sum is its runs' parts, in order.
pub fn attention_chosen(
    alloc: &mut DramAlloc,
    of: Operands<'_>,
    x: &Shape,
    fidelity: Fidelity,
    units: usize,
) -> Result<Work> {
    let Operands {
        q,
        k,
        v,
        ids,
        skip,
        rows,
    } = of;
    q.expect("queries", Elem::F32)?;
    v.expect("values", k.elem)?;
    ids.expect("ids", Elem::I32)?;
    skip.expect("a mask", Elem::Bool)?;
    rows.expect("the queries' rows", Elem::I32)?;
    let (t, n, heads) = (ids.rows, ids.cols, x.kv * x.per);
    let blocks = k.grid()[0];
    if !fits(x, n, k.elem)
        || [q.rows, q.cols] != [t * heads, x.d]
        || k.grid() != [blocks, x.kv]
        || v.grid() != [blocks, x.kv]
        || [skip.rows, skip.cols] != [t, n * x.block]
        || [rows.rows, rows.cols] != [t, heads]
    {
        return Err(shape_error(format!(
            "queries [{}, {}], caches of {:?} and {:?} tiles, ids [{t}, {n}], a mask [{}, {}] in {x:?}",
            q.rows,
            q.cols,
            k.grid(),
            v.grid(),
            skip.rows,
            skip.cols
        )));
    }
    let (dt, kt) = (x.d / 32, n * x.block / 32);
    let (nt, halves, at) =
        plan(dt, kt, n, k.elem).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let steps = kernels(HeadOf {
        d: x.d,
        per: x.per,
        kt,
        nt,
        at,
        kv: k.elem,
        fidelity,
        halves,
        scale: x.scale.into(),
    })?;
    let out = DramTensor::alloc(alloc, q.rows, q.cols)?;
    let ports = tt_isa::dram::PORTS as u32;
    // Row `p` of tile `j` of an index tensor, to the first rows of a slot's two upper faces.
    let row_of = |y: &DramTensor, p: usize, j: usize, to: u64| {
        let range = y.tile(p / 32, j);
        let (half, row) = (p % 32 / 16, p % 16);
        [0usize, 1].map(|f| {
            [
                op::READ,
                range.channel().index() as u32,
                (j * 2 + f) as u32 % ports,
                (range.offset() + TILE_DATA + ((half * 2 + f) * 1024 + row * 64) as u64) as u32,
                (to + TILE_DATA + f as u64 * 1024) as u32,
                64,
                0,
                0,
            ]
        })
    };
    // Datum `n` of such a row, as a record names its first index.
    let index = |at: u64, n: usize| at + (n / 16 * 1024 + n % 16 * 4) as u64;
    // `count` rows of `y`, by their indices, in tile columns `j ..`.
    let rows_of =
        |code: u32, y: &DramTensor, idx: u64, count: usize, [j, cols]: [usize; 2], at: u64| {
            let r = y.tensor_ref().encode();
            [
                [
                    code,
                    idx as u32,
                    count as u32,
                    y.rows as u32,
                    j as u32,
                    cols as u32,
                    at as u32,
                    0,
                ],
                r[0],
                r[1],
            ]
        };
    let (_, slot_bytes) = sizes(k.elem)?;
    let blocks_a_run = nt * 32 / x.block;
    let id_row =
        |c: usize| at.ids + (c / IDS_A_WINDOW) as u64 * IDS_WINDOW + (c % IDS_A_WINDOW) as u64 * 64;
    // Steps' indices of the tileizes, for the reads' places.
    let tileizes: Vec<usize> = (0..steps.len())
        .filter(|&i| matches!(steps[i].0, Part::Tile { .. }))
        .collect();
    let scores: Vec<usize> = (0..steps.len())
        .filter(|&i| steps[i].0 == Part::Score)
        .collect();
    let per_head = steps.len();
    let jobs = (0..t)
        .map(|p| {
            let own = at.rows[p / units.max(1) % 2];
            let mut gathers: Vec<Vec<[u32; 8]>> = vec![Vec::new(); per_head * x.kv];
            let mut scatters = gathers.clone();
            for c in 0..n.div_ceil(32) {
                gathers[0].extend(row_of(ids, p, c, id_row(c)));
            }
            gathers[0].extend(row_of(rows, p, 0, own));
            for h in 0..x.kv {
                let base = h * per_head;
                let its = index(own, h * x.per);
                // Its queries: 16 small reads a row, so while other kernels run, the head
                // before's once its last scores are made. A step's gather runs beside the kernel
                // before it.
                let queries = match h {
                    0 => scores[0],
                    _ => base - per_head + scores[scores.len() - 1] + 2,
                };
                gathers[queries].extend(rows_of(record::SELECT_ROWS, q, its, x.per, [0, dt], at.q));
                scatters[base + per_head - 1].extend(rows_of(
                    record::SCATTER_ROWS,
                    &out,
                    its,
                    x.per,
                    [0, dt],
                    at.o,
                ));
                for (i, (part, _)) in steps.iter().enumerate() {
                    match *part {
                        Part::Mask { b } => {
                            // The position itself: head 0's row.
                            gathers[base + i].extend(rows_of(
                                record::SELECT_ROWS,
                                skip,
                                index(own, 0),
                                1,
                                [b * nt, nt.min(kt - b * nt)],
                                at.mask,
                            ));
                        }
                        Part::Tile { values, b } => {
                            let nth = tileizes.iter().position(|&s| s == i).expect("a tileize");
                            // The tileize that last read these slots: `halves` back, in the head
                            // before if need be. The very first run of a job waits for the ids.
                            let global = |nth: usize, h: usize| h * per_head + tileizes[nth];
                            let all = h * tileizes.len() + nth;
                            let earliest = match all.checked_sub(halves) {
                                Some(a) => global(a % tileizes.len(), a / tileizes.len()) + 2,
                                None => 0,
                            };
                            let first = b * blocks_a_run;
                            let run = blocks_a_run.min(n - first);
                            let pieces = run.div_ceil(BLOCKS_A_READ);
                            let raw =
                                at.raw[(b + usize::from(values) * tileizes.len() / 2) % halves];
                            let y = if values { v } else { k };
                            for (piece, step) in spread(earliest, base + i, pieces).enumerate() {
                                let i0 = first + piece * BLOCKS_A_READ;
                                let count = BLOCKS_A_READ.min(first + run - i0);
                                // Id `i0` of a row: in face 0 or face 1 of its index tile.
                                let idx = index(id_row(i0 / 32), i0 % 32);
                                let to = raw + (piece * BLOCKS_A_READ) as u64 * slot_bytes;
                                gathers[step].extend(read_blocks(y, h, idx, count, to));
                            }
                        }
                        Part::Score | Part::Other => {}
                    }
                }
            }
            let mut job = Vec::with_capacity(3 * gathers.len());
            for (i, (gather, scatter)) in gathers.into_iter().zip(scatters).enumerate() {
                let mut step = steps[i % per_head].1.clone();
                if let Step::Kernel { half, .. } = &mut step {
                    *half = Some((i % 2) as u8);
                }
                job.push(Step::List {
                    what: "chosen attention gather",
                    entries: gather,
                });
                job.push(step);
                job.push(Step::List {
                    what: "chosen attention scatter",
                    entries: scatter,
                });
            }
            crate::tensor::share_semaphore_init(&mut job);
            job
        })
        .collect();
    Ok(Work {
        desc: crate::graph::OpDesc::new("attention_chosen", [q, k, v, ids, skip, rows], [&out]),
        out,
        jobs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run's reads fall on steps in order, none before the earliest, the last at most the
    /// tileize that takes them, and spread over the whole range where there are as many as steps.
    #[test]
    fn reads_are_spread_over_the_steps_before_their_tileize() {
        for (earliest, tile, pieces) in [(0, 0, 4), (5, 6, 4), (2, 9, 4), (9, 7, 3), (3, 3, 1)] {
            let s: Vec<usize> = spread(earliest, tile, pieces).collect();
            assert_eq!(s.len(), pieces);
            assert!(s.windows(2).all(|w| w[0] <= w[1]), "{s:?}");
            assert!(
                s[0] >= earliest.min(tile) && *s.last().unwrap() <= tile,
                "{s:?}"
            );
        }
        assert_eq!(spread(5, 6, 4).collect::<Vec<_>>(), [5, 5, 6, 6]);
    }

    /// Qwen4's row (2,080 keys of 256 columns, BF16) fits a job with both halves, in runs of eight
    /// key tiles; a block that is not one tile is refused.
    #[test]
    fn a_job_fits_the_arena() {
        let x = Shape {
            kv: 2,
            per: 8,
            block: 4,
            d: 256,
            scale: 1.0,
        };
        assert!(fits(&x, 520, Elem::BF16));
        let (nt, _, s) = plan(8, 65, 520, Elem::BF16).unwrap();
        assert_eq!(nt, RUN_TILES);
        assert!(s.bytes <= crate::l1::arena().len());
        assert!(!fits(&Shape { block: 8, ..x }, 520, Elem::BF16));
        assert!(!fits(&x, 521, Elem::BF16));
    }
}
