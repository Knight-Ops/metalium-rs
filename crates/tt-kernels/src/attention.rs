//! Attention for a few query rows a key/value head (a decode step's), as one op: each head's
//! scores, softmax and product with its values computed on one unit, the intermediates kept in
//! L1 (decode-to-bandwidth Phase 1).
//!
//! Bit for bit the composition burn-tt's attention runs for the same operands, which is
//! `Q K^T` (a batched product), the scale and mask (`SCALE_MASK_FILL`), the row maximum with
//! its clamp, `SUB_EXP`, the row sum with its clamp, `DIV`, and `P V`:
//! - a product's output row depends only on its `A` row, so a head's query rows read into rows
//!   `0..m` of `A`'s slots (64-byte face rows, wherever they sit in `q`) give its score rows
//!   there, the same products in the same `K` order;
//! - a reduction over columns never moves a value between rows (`sfpu::reduce::row_offsets`),
//!   and the element-wise kinds are lanewise, so a head's score rows reduce and divide as the
//!   same rows of the stacked `[heads, L]` scores do;
//! - the row-limited programs (`sfpu::ops::code_for_rows`, `reduce::math_programs_rows`; gates
//!   `step200` and the unit gates) compute those `m` rows as the whole-tile programs do. A head's
//!   rows at row 0 matter: built for rows `0..r0 + m`, a head at row 31 of a stacked `q` ran the
//!   whole-tile `SUB_EXP` and `DIV`, ~8 us a score tile (`silicon_probe_attention_rows`).
//!
//! A job is seven blocks on its unit, each a gather list, a kernel and a scatter list
//! (`tensor::Step`): the first reads the heads' query rows, keys, mask and values; the next
//! five read nothing (their operands are the previous kernel's outputs, which the roles'
//! retirement between batches orders); the last writes the heads' rows of the output.
//!
//! A job runs one head or several ([`items_per_job`]): with more heads than units (a batch's
//! sequences), each kernel runs over every head of its job, each head's tiles in its own slots,
//! so a unit pays a block's launch, credits and its reads' wait once for its heads rather than
//! once a head. Each head's tiles go through the same programs, in the same order, as alone: a
//! job of several heads computes each head's bits. The mask, the same row for every head, is
//! read once a job.

use std::sync::Arc;

use tt_isa::dm::{op, record, TILE_DATA, TILE_SLOT};
use tt_isa::format::TileFormat;
use tt_isa::tile::L1Format;

use crate::matmul::{self, Fidelity, LiveRows, OutputTile, SrcRoute, Staging};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce::{self, ReduceOp};
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Result, Step};
use crate::tensor::{TensorError, Work};

/// One key/value head's operands, each the top-left element of its block: `q` of its first query
/// row (row `r` at `q + r` [`Placement::q_step`]), `k` of its `[l, d]` keys (read transposed), `v`
/// of its `[l, dv]` values; and `o`, where its first output row goes (row `r` at `o + r`
/// [`Placement::o_step`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Item {
    pub q: [usize; 2],
    pub k: [usize; 2],
    pub v: [usize; 2],
    pub o: [usize; 2],
}

/// Where the heads' rows lie and go: query row `r` of an item at `q + r q_step`, its output row
/// at `o + r o_step`, in a result of `out` (`[rows, cols]`). Each row is read and written as its
/// own 64-byte face rows, so a row may sit at any row of its tile, and the heads' rows need not
/// be a block: a batch's queries as RoPE leaves them (sequence `b` on row `b`, head `h` at column
/// `h d`), and its context where the projection after attention reads it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    pub q_step: [usize; 2],
    pub o_step: [usize; 2],
    pub out: [usize; 2],
}

impl Placement {
    /// The heads' query rows down their blocks, and their output rows in order along one row:
    /// item `i`'s row `r` at column `(i m + r) dv` of `[1, heads m dv]` ([`Item::stacked`]).
    pub fn stacked(heads: usize, m: usize, dv: usize) -> Self {
        Placement {
            q_step: [1, 0],
            o_step: [0, dv],
            out: [1, heads * m * dv],
        }
    }
}

impl Item {
    /// Head `i`'s operands with its output rows where [`Placement::stacked`] puts them.
    pub fn stacked(
        i: usize,
        m: usize,
        dv: usize,
        q: [usize; 2],
        k: [usize; 2],
        v: [usize; 2],
    ) -> Self {
        Item {
            q,
            k,
            v,
            o: [0, i * m * dv],
        }
    }
}

/// What a job's softmax is.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Softmax {
    /// burn-tt's attention's: the scale and mask (`SCALE_MASK_FILL`), the row maximum clamped
    /// below at `-f32::MAX`, `SUB_EXP`, the row sum clamped below at `f32::MIN_POSITIVE`, `DIV`.
    Clamped,
    /// With an additive bias and a sink logit a row ([`Sinks`]), unclamped, as a model writes it
    /// in Burn: `s = q K^T * scale + bias`, masked to `-inf`; `top = max_pair(max_dim(s), sink)`
    /// (`mask_where(max < sink, sink)`); `e = exp(s - top)`; `e / (sum(e) + exp(sink - top))`.
    /// The sink is a softmax term with no value (attention sinks); the bias a per-row, per-position
    /// one (a relative-position bias, ALiBi). One head a job.
    BiasSink,
    /// One block of a flash-style attention's keys ([`attention_partials`]): `s = q K_b^T * scale +
    /// bias_b`, masked to `-inf`; `m = max(max_dim(s), -f32::MAX)`; `p = exp(s - m)`; `l = sum(p)`;
    /// `o = p V_b`, unnormalized, with `m` and `l` written beside it for the combine. One head a job.
    /// `row_mask`: each row its own mask row (a chunk's rows, each its own causal end), else one
    /// row for every row. `tiled`: a job's rows one whole tile row (32 rows starting on a tile,
    /// written to 32 such rows), read and written as whole tiles; else row by row, face rows.
    BiasPartials { row_mask: bool, tiled: bool },
    /// A flash-style attention's whole rows ([`attention_online`]): `g` query heads of one
    /// key/value head, one tile row of positions each, against one block of `lb` keys a job, the
    /// block's keys, values and mask shared by the `g` heads (their rows see the same positions):
    /// `s = q K_b^T * scale`, masked to `-inf`; `m_b = max(max_dim(s), -f32::MAX)`;
    /// `p = exp(s - m_b)`; `l_b = sum(p)`; `o_b = p V_b`; then the running state, from
    /// `M = -f32::MAX`, `O = L = 0`: `M' = max_pair(M, m_b)`, `a = exp(M - M')`,
    /// `c = exp(m_b - M')`, `O' = O a + o_b c`, `L' = L a + l_b c`; after the last block
    /// `O / max(L, f32::MIN_POSITIVE)`. `row_mask`: each row its own mask row, else one row for all.
    Online { row_mask: bool },
}

/// A [`Softmax::BiasSink`] job's extra operands, row for row with the queries: `bias` the
/// `[q rows, l]` scores' bias, `sink` the sink logits as a column `[q rows, 1]` or a row
/// `[1, q rows]` (a projection's output: query row `r`'s logit at column `r`).
#[derive(Copy, Clone, Debug)]
pub struct Sinks<'a> {
    pub bias: &'a DramTensor,
    pub sink: &'a DramTensor,
}

/// Which of a job's seven kernels run ([`probe_stages`]): bit `s` for kernel `s`.
static PROBE_STAGES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Run only the kernels whose bit is set in `mask` (`qk`, scale and mask, maximum, `SUB_EXP`,
/// sum, `DIV`, `pv`: bits 0-6), the reads and writes kept, so a probe can time each: the result
/// is then wrong. The job's reads go with the first kernel kept and its writes with the last, so
/// `qk` may be left out too (the reads alone beside one small kernel); a mask with none of the
/// seven keeps `qk`. For `silicon_probe_attention_rows` only.
#[doc(hidden)]
pub fn probe_stages(mask: u32) {
    let mask = if mask & 0x7f == 0 { mask | 1 } else { mask };
    PROBE_STAGES.store(mask, std::sync::atomic::Ordering::SeqCst);
}

/// Whether every job's reads are left out ([`probe_skip_gathers`]).
static PROBE_SKIP_GATHERS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Leave out every job's reads (its query rows, keys, mask and values), its kernels and writes
/// kept, so a probe can time what the reads leave: the kernels run on whatever the slots hold and
/// **the result is wrong**. For `silicon_probe_attention_rows` only (A2's bound,
/// `docs/plans/batched-decode.md`).
#[doc(hidden)]
pub fn probe_skip_gathers(on: bool) {
    PROBE_SKIP_GATHERS.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether every job's mask read is left out ([`probe_skip_mask`]).
static PROBE_SKIP_MASK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Leave out every job's read of the mask (its `READ_RUN` of `nt` tiles), everything else kept,
/// so a probe can time what reading the mask once a job costs: the kernels add whatever the
/// mask's slots hold and **the result is wrong**. For `silicon_probe_attention_rows` only
/// (attention's read rate, `docs/plans/batched-decode.md`).
#[doc(hidden)]
pub fn probe_skip_mask(on: bool) {
    PROBE_SKIP_MASK.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether each head's positions run as two halves on two units ([`probe_split`]).
static PROBE_SPLIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Run each head whose positions are an even number of tiles as two jobs, each over half of
/// them on its own unit, the first half's jobs then the second's, both writing the head's rows:
/// flash-decode's reads and kernels with no exchange between the halves, so a probe can time
/// them (the result is then wrong). For `silicon_probe_attention_rows` and
/// `traced_generation_stream_ceiling` only.
#[doc(hidden)]
pub fn probe_split(on: bool) {
    PROBE_SPLIT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Most heads a job of [`attention_rows`] runs ([`probe_heads_a_job`]); 0 for no cap.
static PROBE_HEADS_A_JOB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Run at most `cap` heads a job (0: as many as [`items_per_job`] holds), the deal unchanged
/// otherwise, so a probe can time one head a job against several in one process. The result
/// keeps its bits. For `silicon_probe_attention_rows` only.
#[doc(hidden)]
pub fn probe_heads_a_job(cap: usize) {
    PROBE_HEADS_A_JOB.store(cap, std::sync::atomic::Ordering::SeqCst);
}

/// How many jobs a head runs as under [`probe_split`]: 2 for an even number of position tiles.
#[doc(hidden)]
pub fn probe_runs(l: usize) -> usize {
    let nt = l / 32;
    if PROBE_SPLIT.load(std::sync::atomic::Ordering::Relaxed) && nt >= 2 && nt % 2 == 0 {
        2
    } else {
        1
    }
}

/// Most row writes a job's last block may hold: two 64-byte face rows a row and output tile, for
/// the result and for its packed twin.
const MAX_ROW_WRITES: usize = 128;

/// The slots of one job, in the data arena.
#[derive(Copy, Clone, Debug)]
struct Slots {
    q: u64,
    k: u64,
    mask: u64,
    s: u64,
    t: u64,
    max: u64,
    sum: u64,
    v: u64,
    o: u64,
    /// [`Softmax::BiasSink`] only (else 0): the bias's `nt` tiles, the sink's column, `max < sink`,
    /// the row's `top`, `exp(sink - top)`.
    bias: u64,
    sink: u64,
    lt: u64,
    top: u64,
    se: u64,
    /// [`Softmax::Online`] only (else 0): the running `O` (`g dvt` tiles), `L` and `M` (`g` each),
    /// in two parities (a block's combine reads one and writes the other), and two `g`-tile
    /// scratch columns. `lt`, `top` and `se` are `g` tiles each there: `M < m_b`, `a` and `c`.
    os: [u64; 2],
    ls: [u64; 2],
    mm: [u64; 2],
    x1: u64,
    y1: u64,
    /// [`Softmax::Online`] only (else 0): a tile of the chains' dead-block counts, a row each.
    dead: u64,
}

/// The L1 bytes a job of `g` heads of `[kt, nt, dvt]` tiles takes: each head's `q` tile row,
/// keys, two score buffers, maximum and sum, values and output, and the one mask; the keys and
/// values at `kv_slot` bytes a tile (their format's slot: half an FP32 tile's for BF16), the rest
/// FP32. A [`Softmax::BiasSink`] job (one head) takes `nt + 4` tiles more.
fn bytes_needed([kt, nt, dvt]: [usize; 3], g: usize, kv_slot: u64, softmax: Softmax) -> u64 {
    if let Softmax::Online { .. } = softmax {
        // A head's queries, two score runs, maximum and sum, `o_b`, the state's two parities of
        // `O`, `L` and `M`, `M < m_b`, `a`, `c` and two scratch columns; one mask run and one
        // block of keys and values for every head.
        // And one tile of the chains' dead-block counts (`attention_online`'s `dead`).
        return (g * (kt + 2 * nt + 3 * dvt + 11) + nt + 1) as u64 * TILE_SLOT
            + (kt * nt + nt * dvt) as u64 * kv_slot;
    }
    let extra = match softmax {
        Softmax::Clamped => 0,
        Softmax::BiasSink | Softmax::BiasPartials { .. } => g * (nt + 4),
        Softmax::Online { .. } => 0,
    };
    (g * (kt + 2 * nt + 2 + dvt) + nt + extra) as u64 * TILE_SLOT
        + (g * (kt * nt + nt * dvt)) as u64 * kv_slot
}

fn slot_at(base: u64, n: usize) -> u64 {
    base + n as u64 * TILE_SLOT
}

/// Each head's slots run one after another in each of [`Slots`]' regions: head `i`'s first `q`
/// tile at `q + i kt` slots, its keys at `k + i kt nt` (`kv_slot`s), its scores at `s + i nt`, its
/// maximum at `max + i`, its values at `v + i nt dvt`, its output at `o + i dvt`. One head's
/// layout is the layout of a job of one. The mask comes first, at the arena's base whatever `g`
/// is, so a unit's later jobs find it where its first job read it ([`attention_rows`]).
fn plan_slots(tiles: [usize; 3], g: usize, kv_slot: u64, softmax: Softmax) -> Option<Slots> {
    let [kt, nt, dvt] = tiles;
    let arena = crate::l1::arena();
    let online = matches!(softmax, Softmax::Online { .. });
    let sinks = softmax != Softmax::Clamped && !online;
    if g == 0 || (sinks && g != 1) || bytes_needed(tiles, g, kv_slot, softmax) > arena.len() {
        return None;
    }
    if online {
        // The mask first, as every job's; the keys and values one block for all `g` heads.
        let mut at = arena.base;
        let mut take = |n: usize, slot: u64| {
            let here = at;
            at += n as u64 * slot;
            here
        };
        let mask = take(nt, TILE_SLOT);
        let q = take(g * kt, TILE_SLOT);
        let k = take(kt * nt, kv_slot);
        let s = take(g * nt, TILE_SLOT);
        let t = take(g * nt, TILE_SLOT);
        let max = take(g, TILE_SLOT);
        let sum = take(g, TILE_SLOT);
        let v = take(nt * dvt, kv_slot);
        let o = take(g * dvt, TILE_SLOT);
        let os = [take(g * dvt, TILE_SLOT), take(g * dvt, TILE_SLOT)];
        let ls = [take(g, TILE_SLOT), take(g, TILE_SLOT)];
        let mm = [take(g, TILE_SLOT), take(g, TILE_SLOT)];
        let (lt, top, se) = (take(g, TILE_SLOT), take(g, TILE_SLOT), take(g, TILE_SLOT));
        let (x1, y1) = (take(g, TILE_SLOT), take(g, TILE_SLOT));
        let dead = take(1, TILE_SLOT);
        return Some(Slots {
            q,
            k,
            mask,
            s,
            t,
            max,
            sum,
            v,
            o,
            bias: 0,
            sink: 0,
            lt,
            top,
            se,
            os,
            ls,
            mm,
            x1,
            y1,
            dead,
        });
    }
    let mut at = arena.base;
    let mut take = |n: usize, slot: u64| {
        let here = at;
        at += n as u64 * slot;
        here
    };
    let mask = take(nt, TILE_SLOT);
    let q = take(g * kt, TILE_SLOT);
    let k = take(g * kt * nt, kv_slot);
    let s = take(g * nt, TILE_SLOT);
    let t = take(g * nt, TILE_SLOT);
    let max = take(g, TILE_SLOT);
    let sum = take(g, TILE_SLOT);
    let v = take(g * nt * dvt, kv_slot);
    let o = take(g * dvt, TILE_SLOT);
    let mut extra = |n: usize| if sinks { take(n, TILE_SLOT) } else { 0 };
    Some(Slots {
        q,
        k,
        mask,
        s,
        t,
        max,
        sum,
        v,
        o,
        bias: extra(nt),
        sink: extra(1),
        lt: extra(1),
        top: extra(1),
        se: extra(1),
        os: [0; 2],
        ls: [0; 2],
        mm: [0; 2],
        x1: 0,
        y1: 0,
        dead: 0,
    })
}

/// The route of a job over keys and values of `kv` (F32 or BF16) and its `kv_slot`: TF32 for F32
/// ones, a BF16 `B` moved as is otherwise (`SrcRoute::Edges`; its product the widened `B`'s, bit
/// for bit, gate `step270`).
fn kv_route(kv: Elem) -> Option<SrcRoute> {
    match kv {
        Elem::F32 => Some(SrcRoute::Tf32FromFp32),
        Elem::BF16 => SrcRoute::edges(TileFormat::FP32, TileFormat::BF16),
        _ => None,
    }
}

/// Whether [`attention_rows`] takes a problem of these dims (`[m, d, l, dv]`) whose query rows
/// start at row `r0` of their tile: whole tiles along `d`, `l` and `dv`, a head's rows inside
/// one tile row, and a job inside the data arena and one list. For F32 keys and values; BF16 ones
/// take [`fits_as`].
pub fn fits(dims: [usize; 4], r0: usize) -> bool {
    fits_as(dims, r0, Elem::F32)
}

/// [`fits`] for keys and values of `kv` (F32 or BF16): BF16 ones take half the L1, so longer
/// heads fit (at head_dim 64, 1,344 positions against 960).
pub fn fits_as(dims: [usize; 4], r0: usize, kv: Elem) -> bool {
    fits_with(dims, r0, kv, Softmax::Clamped)
}

/// [`fits_as`] for a job whose softmax is `softmax`: [`Softmax::BiasSink`] takes `nt + 4` tiles
/// more, and its gather list reads each row's bias and sink too.
pub fn fits_with([m, d, l, dv]: [usize; 4], r0: usize, kv: Elem, softmax: Softmax) -> bool {
    let Some(route) = kv_route(kv) else {
        return false;
    };
    let tiles = [d / 32, l / 32, dv / 32];
    // Each row's own mask row: two face rows a row and tile, as its bias.
    let (row_mask_reads, tiled) = match softmax {
        Softmax::BiasPartials { row_mask, tiled } => (
            if row_mask && !tiled {
                2 * m * tiles[1]
            } else {
                0
            },
            tiled,
        ),
        _ => (0, false),
    };
    m >= 1
        && r0 + m <= 32
        && d % 32 == 0
        && l % 32 == 0
        && dv % 32 == 0
        && d > 0
        && l > 0
        && dv > 0
        // A tile row's job writes whole tiles, a few runs, no rows.
        && ((tiled && m == 32) || 4 * m * tiles[2] <= MAX_ROW_WRITES)
        && plan_slots(tiles, 1, route.b_slot(), softmax).is_some()
        && reduce::plan_layout(1, tiles[1]).is_ok()
        && (softmax == Softmax::Clamped
            || (tiled && m == 32)
            || 2 * m * tiles[0] + m * (2 * tiles[1] + 2) + row_mask_reads + 16
                <= tt_isa::dm::LIST_MAX as usize)
}

/// Most entries a job's first block may gather: well inside a list (`tt_isa::dm::LIST_MAX`),
/// beside its credits and the blocks grouped with it.
const MAX_GATHER: usize = 240;

/// The entries a job of `g` heads of `[m, d]` query rows gathers: each head's query face rows,
/// its keys' and its values' records, and the mask's run once.
fn gather_entries(g: usize, m: usize, kt: usize) -> usize {
    g * (2 * m * kt + 10) + 3
}

/// `heads` dealt in jobs of at most `per_job`, listed so that job `j` runs on unit `j % units`
/// (the session's round robin over `min(units, heads)` units). Every unit runs the same number
/// of jobs and at most `ceil(heads / units)` heads; the units with a head more are spread over
/// the grid, each unit's job sizes are rotated so a round mixes them, and the heads are laid out
/// round by round, unit by unit, so a job's heads and a round's are neighbours.
///
/// Measured (`silicon_probe_attention_rows::attention_rows_batched`, the 1.7B's batch-32 op):
/// counting jobs alone (`ceil(heads / per_job)` dealt round robin) put 4 heads where 3 would do
/// (256 heads at 512 positions: 196 against 160 us) and 10 where 9 would; every share on the
/// first units and in its fewest jobs ran 512 positions at 505-513 us against this deal's 485
/// and 256 at 256 against 244-250, though 64 positions at 101 against 106.
fn deal(heads: usize, units: usize, per_job: usize) -> Vec<Vec<usize>> {
    if per_job <= 1 {
        // Head `j` on unit `j % units`, as one head a job always ran.
        return (0..heads).map(|h| vec![h]).collect();
    }
    let units = units.min(heads).max(1);
    let (q, r) = (heads / units, heads % units);
    // No more than any share (`q >= 1`, `per_job >= 2`), so every unit has exactly this many jobs
    // and the round robin stays aligned whichever units hold a head more.
    let rounds = heads.div_ceil(units).div_ceil(per_job);
    let sizes: Vec<Vec<usize>> = (0..units)
        .map(|u| {
            let share = q + usize::from((u + 1) * r / units > u * r / units);
            let mut sizes: Vec<usize> = crate::tensor::runs(share, rounds, per_job)
                .into_iter()
                .map(|run| run.len())
                .collect();
            sizes.rotate_left(u % rounds);
            sizes
        })
        .collect();
    let mut next = 0;
    let mut jobs = Vec::with_capacity(units * rounds);
    for t in 0..rounds {
        for unit in &sizes {
            jobs.push((next..next + unit[t]).collect());
            next += unit[t];
        }
    }
    jobs
}

/// The units `jobs` jobs of [`attention_rows`] built for `units` run on: job `j` on unit
/// `j % job_units(units, jobs)` (`Session::enqueue_work`'s round robin). [`attention_rows`] reads
/// the mask only in each unit's first job, so the session runs its jobs on exactly these.
pub fn job_units(units: usize, jobs: usize) -> usize {
    units.min(jobs).max(1)
}

/// Most heads one job of [`attention_rows`] holds for a problem of these dims (`[m, d, l, dv]`)
/// with keys and values of `kv`: every head's slots in the data arena, the job's gather and its
/// row writes each inside one list, and each kernel's plan placed. 1 where no more fit (as
/// [`fits_as`] decides one); 0 where [`fits_as`] refuses one.
pub fn items_per_job([m, d, l, dv]: [usize; 4], kv: Elem) -> usize {
    let Some(route) = kv_route(kv) else {
        return 0;
    };
    if !fits_as([m, d, l, dv], 0, kv) {
        return 0;
    }
    let [kt, nt, dvt] = [d / 32, l / 32, dv / 32];
    let fits = |g: usize| {
        4 * m * dvt * g <= MAX_ROW_WRITES
            && gather_entries(g, m, kt) <= MAX_GATHER
            && plan_slots([kt, nt, dvt], g, route.b_slot(), Softmax::Clamped).is_some()
            && reduce::plan_layout(g, nt).is_ok()
            && sk::plan_layout(g * nt, sk::Operands::Binary).is_ok()
            && matmul::plan_layout_in([1, kt, g * nt], L1Format::Fp32, Staging::Slots).is_ok()
            && matmul::plan_layout_in([1, nt, g * dvt], L1Format::Fp32, Staging::Slots).is_ok()
    };
    (1..=MAX_ROW_WRITES)
        .take_while(|&g| fits(g))
        .last()
        .unwrap_or(1)
}

/// The kernels of a job of `g` heads, memoised: they name only L1 addresses, so every job of
/// every step with the same tiles, heads, rows and scale shares them.
#[allow(clippy::too_many_arguments)]
fn kernels(
    tiles: [usize; 3],
    g: usize,
    rows: usize,
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    softmax: Softmax,
) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (
        [usize; 3],
        usize,
        usize,
        u32,
        SrcRoute,
        Fidelity,
        bool,
        u64,
        Softmax,
        OnlineTrim,
    );
    // Each job's steps with what their plans reached and needed, noted again on every hit
    // (`crate::l1::note_planned`); by the arena's end too, where they were planned.
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let key = (
        tiles,
        g,
        rows,
        scale.to_bits(),
        route,
        fidelity,
        unpack_b,
        crate::l1::arena().end,
        softmax,
        online_trim(scale),
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = build_kernels(tiles, g, rows, scale, route, fidelity, unpack_b, softmax);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("attention rows: {what}"))
}

#[allow(clippy::too_many_arguments)]
fn build_kernels(
    [kt, nt, dvt]: [usize; 3],
    g: usize,
    rows: usize,
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    softmax: Softmax,
) -> Result<Vec<Step>> {
    let kv_slot = route.b_slot();
    let at = plan_slots([kt, nt, dvt], g, kv_slot, softmax)
        .ok_or_else(|| shape_error("the job does not fit L1"))?;
    // The job's slots, up to its last: what the op reaches in `DATA` (`trace::OpRecord::l1_top`).
    // Its products' and reductions' own layouts note far less, and a busy unit's weight prefetch
    // lands above the highest top the ops before its product noted (`Session::busy_start`): left
    // out, a 1.7B step at 512 positions read `B` over its own `K` and `V` slots and chose other
    // tokens (found 2026-10-26, `silicon_bench_models::traced_generation`, 256-token prompt).
    crate::l1::note_planned_top(
        crate::l1::arena().base + bytes_needed([kt, nt, dvt], g, kv_slot, softmax),
    );
    let fmts = route.src_formats();
    let live = LiveRows::for_rows(rows);
    let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
    let kv = |base: u64, n: usize| base + n as u64 * kv_slot;
    let matmul_step = |outputs: Vec<OutputTile>, shape: [usize; 3], b_transposed: bool| {
        let layout =
            matmul::plan_layout_in(shape, L1Format::Fp32, Staging::Slots).map_err(shape_error)?;
        let (roles, mop) = matmul::matmul_kernel_with(
            &outputs,
            layout.sems,
            fmts,
            fidelity,
            false,
            b_transposed,
            live,
        );
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new(mop),
            loops: Default::default(),
            half: None,
        })
    };
    // `S = q K^T`: head `i`'s output tile `j` accumulates `K` tile `kk` of its `q` row with its
    // key tile `(kk, j)` of `K^T`, as `record::GATHER` lays them.
    let qk = (0..g)
        .flat_map(|i| {
            (0..nt).map(move |j| OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.q, i * kt + kk), kv(at.k, i * kt * nt + kk * nt + j)))
                    .collect(),
                out: slot(at.s, i * nt + j) + TILE_DATA,
            })
        })
        .collect();
    let qk = matmul_step(qk, [1, kt, g * nt], unpack_b)?;
    // Over every head's `nt` scores in turn: a column (the maximum, the sum) one slot a head, the
    // mask's run of `nt` the same for each.
    let sfpu_step = |kind: u32, scalars: [f32; 2], bcast: Broadcast, a: u64, b: u64, out: u64| {
        let (operands, code) =
            crate::sfpu::ops::code_for_rows(kind, scalars, bcast, rows as u32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(g * nt, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles: g * nt,
            a_at: a,
            b_at: Some(b),
            b_once: bcast == Broadcast::Col,
            b_per: Some(nt),
            c_at: None,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    // Any element-wise kind over `tiles` tiles of a job of one head: `a`, then `b` (a column held
    // once where `bcast` is `Col`) and `c` where the kind takes them.
    let sfpu_on = |kind: u32,
                   scalars: [f32; 2],
                   bcast: Broadcast,
                   tiles: usize,
                   [a, b, c]: [Option<u64>; 3],
                   out: u64| {
        let (operands, code) =
            crate::sfpu::ops::code_for_rows(kind, scalars, bcast, rows as u32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles,
            a_at: a.ok_or_else(|| shape_error("an element-wise step with no operand"))?,
            b_at: b,
            b_once: bcast == Broadcast::Col,
            b_per: None,
            c_at: c,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    // [`sfpu_on`] over runs of `per` tiles, an item's `B` each (`sk::Layout::b_per`): a column a
    // head where `bcast` is `Col`, else one run every head reads in turn.
    let sfpu_per = |kind: u32,
                    scalars: [f32; 2],
                    bcast: Broadcast,
                    tiles: usize,
                    [a, b, c]: [Option<u64>; 3],
                    per: usize,
                    out: u64| {
        let (operands, code) =
            crate::sfpu::ops::code_for_rows(kind, scalars, bcast, rows as u32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles,
            a_at: a.ok_or_else(|| shape_error("an element-wise step with no operand"))?,
            b_at: b,
            b_once: bcast == Broadcast::Col,
            b_per: Some(per),
            c_at: c,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    // An element-wise kernel of `operands` running `code` over `tiles` tiles: `b` held once (each
    // item's, over runs of `per`, where `per` is given) or a tile each.
    let kernel_of = |operands: sk::Operands,
                     code: crate::code::Code,
                     tiles: usize,
                     [a, b, c]: [Option<u64>; 3],
                     b_once: bool,
                     b_per: Option<usize>,
                     out: u64| {
        let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles,
            a_at: a.ok_or_else(|| shape_error("an element-wise step with no operand"))?,
            b_at: b,
            b_once,
            b_per,
            c_at: c,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    let program = |kind: u32, bcast: Broadcast| {
        crate::sfpu::ops::code_for_rows(kind, [0.0, 0.0], bcast, rows as u32)
            .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))
    };
    // A column step whose result is then copied from column 0 into every column
    // ([`crate::sfpu::Program::broadcast_col0`], raw bits): a whole tile its readers need not
    // broadcast again, tile by tile ([`OnlineTrim`]).
    let col_whole = |kind: u32, abc: [Option<u64>; 3], out: u64| {
        let (operands, code) = program(kind, Broadcast::None)?;
        let mut p = crate::sfpu::Program::new();
        p.broadcast_col0(sk::OUT_ROW);
        kernel_of(
            operands,
            code.then(p.finish_code()),
            g,
            abc,
            false,
            None,
            out,
        )
    };
    // `kind` of `a`, `tiles` of them a head, by its head's whole-tile `b` (from [`col_whole`]),
    // held over the head's run; `per_item: false` (the trim's negative control) holds the first
    // head's for every head.
    let held = |kind: u32, a: u64, b: u64, tiles: usize, per_item: bool, out: u64| {
        let (operands, code) = program(kind, Broadcast::None)?;
        kernel_of(
            operands,
            code,
            g * tiles,
            [Some(a), Some(b), None],
            true,
            per_item.then_some(tiles),
            out,
        )
    };
    // A head's `nt` scores into its own output slot.
    let reduce_step = |op: ReduceOp, clamp: Option<f32>, input: u64, out: u64| {
        let planned = reduce::plan_layout(g, nt).map_err(shape_error)?;
        let layout = reduce::Layout {
            in_at: input,
            out_at: out,
            ..planned
        };
        // Only the row groups of the head's rows: the reduction and its clamp leave the others.
        let (inputs, mut fin) = reduce::math_programs_rows(op, nt, 32, rows as u32);
        if let Some(clamp) = clamp {
            let clamp = crate::sfpu::with_rows(rows as u32, || {
                crate::sfpu::ops::exact_in_place(kind_sfpu::CLAMP_MIN, [clamp, 0.0], sk::OUT_ROW)
            })
            .ok_or_else(|| shape_error("a reduction's clamp is no exact kind"))?;
            fin.extend(clamp);
        }
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(reduce::roles(&layout, &inputs, &fin)),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        })
    };
    // `O = P V`: `P` is the division's output, `K` tile `kk` of head `i`'s output tile `j` its
    // value tile `(kk, j)`.
    let pv = (0..g)
        .flat_map(|i| {
            (0..dvt).map(move |j| OutputTile {
                pairs: (0..nt)
                    .map(|kk| {
                        (
                            slot(at.t, i * nt + kk),
                            kv(at.v, i * nt * dvt + kk * dvt + j),
                        )
                    })
                    .collect(),
                out: slot(at.o, i * dvt + j) + TILE_DATA,
            })
        })
        .collect();
    let pv = matmul_step(pv, [1, nt, g * dvt], false)?;
    if let Softmax::Online { row_mask } = softmax {
        // [`ONLINE_STEPS`]' order: the block's part, each parity's combine, the state's start,
        // each parity's result.
        let mask_bcast = if row_mask {
            Broadcast::None
        } else {
            Broadcast::Row
        };
        let none = None;
        let gn = g * nt;
        // The trim ([`OnlineTrim`]): with the scale folded into the queries, the products land in
        // `t`, where the scale's step would have put the scaled scores.
        let trim = online_trim(scale);
        let scores = if trim.fold_scale { at.t } else { at.s };
        // One block of keys and values for every head.
        let qk = (0..g)
            .flat_map(|i| {
                (0..nt).map(move |j| OutputTile {
                    pairs: (0..kt)
                        .map(|kk| (slot(at.q, i * kt + kk), kv(at.k, kk * nt + j)))
                        .collect(),
                    out: slot(scores, i * nt + j) + TILE_DATA,
                })
            })
            .collect();
        let pv = (0..g)
            .flat_map(|i| {
                (0..dvt).map(move |j| OutputTile {
                    pairs: (0..nt)
                        .map(|kk| (slot(at.t, i * nt + kk), kv(at.v, kk * dvt + j)))
                        .collect(),
                    out: slot(at.o, i * dvt + j) + TILE_DATA,
                })
            })
            .collect();
        // Column-0 programs for the combine's column steps, and the scores' exponentials over
        // arguments known `<= 0` ([`OnlineTrim`]).
        let col0 = |on: bool, f: &dyn Fn() -> Result<Step>| match on {
            true => crate::sfpu::with_col0(f),
            false => f(),
        };
        let nonpos = |f: &dyn Fn() -> Result<Step>| crate::sfpu::ops::with_nonpositive_exp(f);
        let mut steps = vec![
            matmul_step(qk, [1, kt, gn], unpack_b)?,
            if trim.fold_scale {
                // Not a block's step: the queries scaled in place once a chain, before its first
                // block's products (`(q s) k = (q k) s` exactly for `s` a power of two).
                sfpu_on(
                    crate::kind::MUL_SCALAR,
                    [scale, 0.0],
                    Broadcast::None,
                    g * kt,
                    [Some(at.q), none, none],
                    at.q,
                )?
            } else {
                sfpu_on(
                    crate::kind::MUL_SCALAR,
                    [scale, 0.0],
                    Broadcast::None,
                    gn,
                    [Some(at.s), none, none],
                    at.t,
                )?
            },
            sfpu_per(
                kind_sfpu::MASK_FILL,
                [f32::NEG_INFINITY, 0.0],
                mask_bcast,
                gn,
                [Some(at.t), Some(at.mask), none],
                nt,
                at.s,
            )?,
            // The block's maximum, clamped below at `-f32::MAX` (a block all masked: `p` 0).
            reduce_step(ReduceOp::Max, Some(-f32::MAX), at.s, at.max)?,
            nonpos(&|| {
                sfpu_per(
                    kind_sfpu::SUB_EXP,
                    [0.0, 0.0],
                    Broadcast::Col,
                    gn,
                    [Some(at.s), Some(at.max), none],
                    nt,
                    at.t,
                )
            })?,
            reduce_step(ReduceOp::Sum, None, at.t, at.sum)?,
            matmul_step(pv, [1, nt, g * dvt], false)?,
        ];
        let col = |kind, abc, out| sfpu_on(kind, [0.0, 0.0], Broadcast::None, g, abc, out);
        for p in 0..2 {
            let (m_in, m_out) = (at.mm[p], at.mm[1 - p]);
            steps.extend([
                // `M' = max_pair(M, m_b)`: `mask_where(M < m_b, m_b)`. Column steps: their every
                // reader reads column 0 (a column broadcast, or the next block's column steps).
                col0(true, &|| {
                    col(kind_sfpu::LT, [Some(m_in), Some(at.max), none], at.lt)
                })?,
                col0(true, &|| {
                    col(
                        kind_sfpu::MASK_WHERE,
                        [Some(m_in), Some(at.lt), Some(at.max)],
                        m_out,
                    )
                })?,
                // `a` and `c`, made whole tiles here, once a head.
                col0(true, &|| {
                    nonpos(&|| {
                        col_whole(kind_sfpu::SUB_EXP, [Some(m_in), Some(m_out), none], at.top)
                    })
                })?,
                col0(true, &|| {
                    nonpos(&|| {
                        col_whole(kind_sfpu::SUB_EXP, [Some(at.max), Some(m_out), none], at.se)
                    })
                })?,
                // `O' = O a + o_b c` (the scores' runs free by now: `x` in `s`, `y` in `t`), each
                // head's whole `c` and `a` held over its run. Every column is read: column 0 alone
                // here is a negative control (`wrong`), as is the first head's `c` for every head
                // (`wrong_head`).
                col0(trim.wrong, &|| {
                    held(crate::kind::MUL, at.o, at.se, dvt, !trim.wrong_head, at.s)
                })?,
                held(crate::kind::MUL, at.os[p], at.top, dvt, true, at.t)?,
                sfpu_on(
                    crate::kind::ADD,
                    [0.0, 0.0],
                    Broadcast::None,
                    g * dvt,
                    [Some(at.s), Some(at.t), none],
                    at.os[1 - p],
                )?,
                // `L' = L a + l_b c`: column steps.
                col0(true, &|| {
                    held(crate::kind::MUL, at.sum, at.se, 1, true, at.x1)
                })?,
                col0(true, &|| {
                    held(crate::kind::MUL, at.ls[p], at.top, 1, true, at.y1)
                })?,
                col0(true, &|| {
                    col(
                        crate::kind::ADD,
                        [Some(at.x1), Some(at.y1), none],
                        at.ls[1 - p],
                    )
                })?,
            ]);
        }
        let fill = |value: f32, tiles: usize, out: u64| {
            sfpu_on(
                kind_sfpu::FILL,
                [value, 0.0],
                Broadcast::None,
                tiles,
                [Some(at.max), none, none],
                out,
            )
        };
        steps.extend([
            fill(-f32::MAX, g, at.mm[0])?,
            fill(0.0, g * dvt, at.os[0])?,
            fill(0.0, g, at.ls[0])?,
        ]);
        for p in 0..2 {
            steps.extend([
                sfpu_on(
                    kind_sfpu::CLAMP_MIN,
                    [f32::MIN_POSITIVE, 0.0],
                    Broadcast::None,
                    g,
                    [Some(at.ls[p]), none, none],
                    at.x1,
                )?,
                sfpu_per(
                    kind_sfpu::DIV,
                    [0.0, 0.0],
                    Broadcast::Col,
                    g * dvt,
                    [Some(at.os[p]), Some(at.x1), none],
                    dvt,
                    at.s,
                )?,
            ]);
        }
        // The state's start in parity 1 too, for a chain whose first blocks are skipped dead
        // (`attention_online`'s dead counts): its first live block may read either parity.
        steps.extend([
            fill(-f32::MAX, g, at.mm[1])?,
            fill(0.0, g * dvt, at.os[1])?,
            fill(0.0, g, at.ls[1])?,
        ]);
        debug_assert_eq!(steps.len(), ONLINE_STEPS.init1 + 3);
        return Ok(steps);
    }
    if let Softmax::BiasPartials { row_mask, .. } = softmax {
        let mask_bcast = if row_mask {
            Broadcast::None
        } else {
            Broadcast::Row
        };
        // One head: the steps `tt_models::attention_sinks::attention_sinks_flash`'s block part
        // runs, on the same values in the same order; `P` is the exponentials, in `s`.
        let one = |kind, scalars, bcast, a, out| sfpu_on(kind, scalars, bcast, nt, a, out);
        let none = None;
        let pv_s = (0..dvt)
            .map(|j| OutputTile {
                pairs: (0..nt)
                    .map(|kk| (slot(at.s, kk), kv(at.v, kk * dvt + j)))
                    .collect(),
                out: slot(at.o, j) + TILE_DATA,
            })
            .collect();
        return Ok(vec![
            qk,
            one(
                crate::kind::MUL_SCALAR,
                [scale, 0.0],
                Broadcast::None,
                [Some(at.s), none, none],
                at.t,
            )?,
            one(
                crate::kind::ADD,
                [0.0, 0.0],
                Broadcast::None,
                [Some(at.t), Some(at.bias), none],
                at.s,
            )?,
            one(
                kind_sfpu::MASK_FILL,
                [f32::NEG_INFINITY, 0.0],
                mask_bcast,
                [Some(at.s), Some(at.mask), none],
                at.t,
            )?,
            // The block's maximum, clamped below at `-f32::MAX` (a block all masked: `p` 0, not NaN).
            reduce_step(ReduceOp::Max, Some(-f32::MAX), at.t, at.max)?,
            one(
                kind_sfpu::SUB_EXP,
                [0.0, 0.0],
                Broadcast::Col,
                [Some(at.t), Some(at.max), none],
                at.s,
            )?,
            reduce_step(ReduceOp::Sum, None, at.s, at.sum)?,
            matmul_step(pv_s, [1, nt, dvt], false)?,
        ]);
    }
    if softmax == Softmax::BiasSink {
        // One head (`plan_slots`). Each step the op a model's composition runs, on the same
        // values in the same order.
        let one = |kind, scalars, bcast, a, out| sfpu_on(kind, scalars, bcast, nt, a, out);
        let col = |kind, a, out| sfpu_on(kind, [0.0, 0.0], Broadcast::None, 1, a, out);
        let none = None;
        return Ok(vec![
            qk,
            // `s * scale`, `+ bias`, then the mask.
            one(
                crate::kind::MUL_SCALAR,
                [scale, 0.0],
                Broadcast::None,
                [Some(at.s), none, none],
                at.t,
            )?,
            one(
                crate::kind::ADD,
                [0.0, 0.0],
                Broadcast::None,
                [Some(at.t), Some(at.bias), none],
                at.s,
            )?,
            one(
                kind_sfpu::MASK_FILL,
                [f32::NEG_INFINITY, 0.0],
                Broadcast::Row,
                [Some(at.s), Some(at.mask), none],
                at.t,
            )?,
            // The row's maximum, then `max_pair` with the sink: `mask_where(max < sink, sink)`.
            reduce_step(ReduceOp::Max, None, at.t, at.max)?,
            col(kind_sfpu::LT, [Some(at.max), Some(at.sink), none], at.lt)?,
            col(
                kind_sfpu::MASK_WHERE,
                [Some(at.max), Some(at.lt), Some(at.sink)],
                at.top,
            )?,
            // `e = exp(s - top)`, its sum, plus `exp(sink - top)`, then `e / denom`.
            one(
                kind_sfpu::SUB_EXP,
                [0.0, 0.0],
                Broadcast::Col,
                [Some(at.t), Some(at.top), none],
                at.s,
            )?,
            reduce_step(ReduceOp::Sum, None, at.s, at.sum)?,
            col(
                kind_sfpu::SUB_EXP,
                [Some(at.sink), Some(at.top), none],
                at.se,
            )?,
            col(crate::kind::ADD, [Some(at.sum), Some(at.se), none], at.max)?,
            one(
                kind_sfpu::DIV,
                [0.0, 0.0],
                Broadcast::Col,
                [Some(at.s), Some(at.max), none],
                at.t,
            )?,
            pv,
        ]);
    }
    let scale_mask = sfpu_step(
        kind_sfpu::SCALE_MASK_FILL,
        [scale, f32::NEG_INFINITY],
        Broadcast::Row,
        at.s,
        at.mask,
        at.t,
    )?;
    let max = reduce_step(ReduceOp::Max, Some(-f32::MAX), at.t, at.max)?;
    let sub_exp = sfpu_step(
        kind_sfpu::SUB_EXP,
        [0.0, 0.0],
        Broadcast::Col,
        at.t,
        at.max,
        at.s,
    )?;
    let sum = reduce_step(ReduceOp::Sum, Some(f32::MIN_POSITIVE), at.s, at.sum)?;
    let div = sfpu_step(
        kind_sfpu::DIV,
        [0.0, 0.0],
        Broadcast::Col,
        at.s,
        at.sum,
        at.t,
    )?;
    Ok(vec![qk, scale_mask, max, sub_exp, sum, div, pv])
}

/// `softmax(scale q_i K_i^T, masked) V_i` for each key/value head `i` of `items`, as one op:
/// `q_i` is `[m, d]`, `K_i` `[l, d]`, `V_i` `[l, dv]`, `mask` the `[1, l]` positions not
/// attended (`true`), the same for every row. The result is `place.out`, each head's output rows
/// where `place` puts them ([`Placement`]; [`Placement::stacked`] makes the `[1, items.len() m dv]`
/// row, the `[items.len() m, dv]` stack of the heads' rows in row-major order, which is the row a
/// projection after attention reads); its padding is undefined. `twin`, if given for a result of
/// one row (`[cols / 32, 32]`), receives the row packed (`tensor::pack_row`'s layout), as an
/// element-wise op's packed twin.
///
/// The placement moves bytes only: each head's query rows are read into rows `0..m` of its `A`
/// slots, and its output rows written from rows `0..m` of its result, wherever they lie, so every
/// placement computes the same bits.
///
/// The heads are dealt in jobs for `units` units: one job a unit, each of up to
/// [`items_per_job`] heads in order, more jobs where a unit's heads would not fit one.
///
/// Refused unless [`fits_as`] holds for every head, and for F32 queries on the TF32 route. The keys
/// and values are F32, or BF16 (a BF16 KV cache) read as they lie: their products those of the
/// widened keys and values, bit for bit (`SrcRoute::Edges`), the keys' transpose the unpacker's
/// (`unpack_b` must be on).
#[allow(clippy::too_many_arguments)]
pub fn attention_rows(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    items: &[Item],
    place: Placement,
    [m, d, l, dv]: [usize; 4],
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    twin: Option<&DramTensor>,
    units: usize,
    sinks: Option<Sinks<'_>>,
) -> Result<Work> {
    attention_rows_into(
        alloc,
        q,
        k,
        v,
        mask,
        items,
        place,
        [m, d, l, dv],
        scale,
        route,
        fidelity,
        unpack_b,
        twin,
        units,
        sinks,
        None,
    )
}

/// [`attention_rows`] with its result written into `into` where given (a tensor the caller holds,
/// of `place.out`'s dims, F32): only the items' output rows are written, the rest of `into` left
/// as it is. Tensor parallelism runs each card's key/value heads into its columns of one
/// whole-width context this way (`docs/plans/tensor-parallelism.md` T4 v2). The work's `out` then
/// owns none of `into`'s slots; no twin is made.
#[allow(clippy::too_many_arguments)]
pub fn attention_rows_into(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    items: &[Item],
    place: Placement,
    [m, d, l, dv]: [usize; 4],
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    twin: Option<&DramTensor>,
    units: usize,
    sinks: Option<Sinks<'_>>,
    into: Option<&DramTensor>,
) -> Result<Work> {
    q.expect("attention rows' queries", Elem::F32)?;
    let softmax = match sinks {
        None => Softmax::Clamped,
        Some(x) => {
            x.bias.expect("attention rows' bias", Elem::F32)?;
            x.sink.expect("attention rows' sink logits", Elem::F32)?;
            if [x.bias.rows, x.bias.cols] != [q.rows, l]
                || ![[q.rows, 1], [1, q.rows]].contains(&[x.sink.rows, x.sink.cols])
            {
                return Err(shape_error(format!(
                    "a [{}, {}] bias and [{}, {}] sinks for [{}, {}] queries over {l} positions",
                    x.bias.rows, x.bias.cols, x.sink.rows, x.sink.cols, q.rows, q.cols
                )));
            }
            // The bias's and sinks' rows are the queries' rows: each head's rows down `q`, from
            // its column 0.
            if place.q_step != [1, 0] || items.iter().any(|item| item.q[1] != 0) {
                return Err(shape_error(format!(
                    "a bias and sinks for query rows a step of {:?} apart",
                    place.q_step
                )));
            }
            Softmax::BiasSink
        }
    };
    v.expect("attention rows' values", k.elem)?;
    mask.expect("attention rows' mask", Elem::Bool)?;
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let packed = route.packed_b().is_some();
    // The mover transposes FP32 datums alone: BF16 keys are transposed by the unpacker.
    if packed && !unpack_b {
        return Err(shape_error(
            "BF16 keys are read transposed by the unpacker, which is off",
        ));
    }
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| shape_error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    if items.is_empty() {
        return Err(shape_error("no heads"));
    }
    if (mask.rows, mask.cols) != (1, l) {
        return Err(shape_error(format!(
            "a [{}, {}] mask for {l} positions",
            mask.rows, mask.cols
        )));
    }
    let [kt, nt, dvt] = [d / 32, l / 32, dv / 32];
    let row_at =
        |at: [usize; 2], step: [usize; 2], r: usize| [at[0] + r * step[0], at[1] + r * step[1]];
    // Every output row inside the result, on whole tiles of columns, and no two overlapping: the
    // jobs write them concurrently.
    let [out_rows, out_cols] = place.out;
    let mut written: Vec<[usize; 2]> = items
        .iter()
        .flat_map(|item| (0..m).map(move |r| row_at(item.o, place.o_step, r)))
        .collect();
    written.sort_unstable();
    if let Some([or, oc]) = written
        .iter()
        .copied()
        .find(|&[or, oc]| or >= out_rows || oc % 32 != 0 || oc + dv > out_cols)
    {
        return Err(shape_error(format!(
            "an output row at [{or}, {oc}] of [{out_rows}, {out_cols}]"
        )));
    }
    if let Some(w) = written
        .windows(2)
        .find(|w| w[0][0] == w[1][0] && w[0][1] + dv > w[1][1])
    {
        return Err(shape_error(format!(
            "output rows at {:?} and {:?} overlap",
            w[0], w[1]
        )));
    }
    let out = match into {
        Some(t) => {
            if [t.rows, t.cols] != [out_rows, out_cols] || t.elem != Elem::F32 || twin.is_some() {
                return Err(shape_error(format!(
                    "attention rows' [{out_rows}, {out_cols}] F32 result into a [{}, {}] {:?} \
                     tensor{}",
                    t.rows,
                    t.cols,
                    t.elem,
                    if twin.is_some() { " with a twin" } else { "" }
                )));
            }
            t.alias()
        }
        None => DramTensor::alloc(alloc, out_rows, out_cols)?,
    };
    if let Some(t) = twin {
        if out_rows != 1 || (t.rows, t.cols) != (out_cols / 32, 32) {
            alloc.free(&out.placement);
            return Err(shape_error(format!(
                "a twin [{}, {}] for a result of [{out_rows}, {out_cols}]",
                t.rows, t.cols
            )));
        }
    }
    // A bias and sinks are the whole row's: no split of its positions.
    let runs = if sinks.is_some() { 1 } else { probe_runs(l) };
    let (l, nt) = (l / runs, nt / runs);
    // Each run of positions (`probe_split`) of each head, dealt in jobs of up to `per_job` heads:
    // one a unit while there is a head for each, more if a unit's would not fit one job.
    let heads: Vec<(usize, Item)> = (0..runs)
        .flat_map(|run| {
            items.iter().enumerate().map(move |(i, item)| {
                (
                    i,
                    Item {
                        k: [item.k[0] + run * l, item.k[1]],
                        v: [item.v[0] + run * l, item.v[1]],
                        ..*item
                    },
                )
            })
        })
        .collect();
    let per_job = if runs > 1 || sinks.is_some() {
        1
    } else {
        let cap = PROBE_HEADS_A_JOB.load(std::sync::atomic::Ordering::Relaxed);
        let fits = items_per_job([m, d, l, dv], k.elem).max(1);
        if cap == 0 {
            fits
        } else {
            fits.min(cap)
        }
    };
    let result = (|| {
        let rmask = mask.tensor_ref();
        let rq = q.tensor_ref().encode();
        let deal = deal(heads.len(), units, per_job);
        // Job `j` runs on unit `j % spread`, its jobs in order: the first `spread` are each unit's
        // first, and only they read the mask. A unit's later jobs find it in the same slot (the
        // arena's base, `plan_slots`), which no job writes: the same bytes in the same place, so
        // the same bits, and `nt` tiles a unit rather than a job (attention's read rate,
        // `docs/plans/batched-decode.md`: ~40 MB a layer at batch 32's Step(512)).
        let spread = job_units(units, deal.len());
        let mut jobs = Vec::with_capacity(deal.len());
        for (j, job) in deal.into_iter().enumerate() {
            let job_heads: Vec<(usize, Item)> = job.iter().map(|&h| heads[h]).collect();
            let g = job_heads.len();
            let at = plan_slots([kt, nt, dvt], g, route.b_slot(), softmax)
                .ok_or_else(|| shape_error("the job does not fit L1"))?;
            let steps = kernels(
                [kt, nt, dvt],
                g,
                m,
                scale,
                route,
                fidelity,
                unpack_b,
                softmax,
            )?;
            let gather_flags = |a_t: bool, b_t: bool, kk: usize| {
                u32::from(a_t) | u32::from(b_t) << 1 | (kk as u32) << 8
            };
            let mut gather = Vec::with_capacity(gather_entries(g, m, kt));
            let mut values = Vec::with_capacity(5 * g);
            let mut writes = Vec::with_capacity(4 * m * dvt * g);
            for (p, &(i, item)) in job_heads.iter().enumerate() {
                // Each query row on its own: any row of its tile.
                let rows_q: Vec<[usize; 2]> =
                    (0..m).map(|r| row_at(item.q, place.q_step, r)).collect();
                if !fits_with([m, d, l, dv], 0, k.elem, softmax)
                    || rows_q
                        .iter()
                        .any(|&[qr, qc]| qr >= q.rows || qc % 32 != 0 || qc + d > q.cols)
                {
                    return Err(shape_error(format!(
                        "head {i}'s [{m}, {d}] query rows at {:?} (a step of {:?}) of [{}, {}]",
                        item.q, place.q_step, q.rows, q.cols
                    )));
                }
                let rk = block_ref(k, item.k, [l, d], "a head's keys")?;
                let rv = block_ref(v, item.v, [l, dv], "a head's values")?;
                let q_at = slot_at(at.q, p * kt);
                let k_at = at.k + (p * kt * nt) as u64 * route.b_slot();
                let t_at = slot_at(at.t, p * nt);
                let v_at = at.v + (p * nt * dvt) as u64 * route.b_slot();
                let o_at = slot_at(at.o, p * dvt);
                // The head's query rows into rows `0..m` of its `A` slots, two 64-byte face rows
                // a row and `K` tile, wherever they sit in `q`: every head then computes only its
                // own rows (a product's output row is its `A` row's alone).
                for (r, &[qr, qc]) in rows_q.iter().enumerate() {
                    let rr = (qr % 32) as u64;
                    for kk in 0..kt {
                        let src = q.tile(qr / 32, qc / 32 + kk);
                        for half in 0..2u64 {
                            gather.push([
                                op::READ,
                                src.channel().index() as u32,
                                ((r + kk) % tt_isa::dram::PORTS as usize) as u32,
                                (src.offset()
                                    + TILE_DATA
                                    + (2 * (rr / 16) + half) * 1024
                                    + (rr % 16) * 64) as u32,
                                (q_at
                                    + kk as u64 * TILE_SLOT
                                    + TILE_DATA
                                    + (2 * (r as u64 / 16) + half) * 1024
                                    + (r as u64 % 16) * 64) as u32,
                                64,
                                0,
                                0,
                            ]);
                        }
                    }
                }
                // A bias and sinks (one head a job): the head's rows of each, as its query rows
                // (rows `0..m` of their slots, two 64-byte face rows a row and tile; the sinks'
                // column 0 is the left face).
                if let Some(x) = sinks {
                    let face =
                        |t: &DramTensor, row: usize, col: usize, r: u64, half: u64, at: u64| {
                            let src = t.tile(row / 32, col);
                            let rr = (row % 32) as u64;
                            [
                                op::READ,
                                src.channel().index() as u32,
                                ((r + half) % tt_isa::dram::PORTS as u64) as u32,
                                (src.offset()
                                    + TILE_DATA
                                    + (2 * (rr / 16) + half) * 1024
                                    + (rr % 16) * 64) as u32,
                                (at + TILE_DATA + (2 * (r / 16) + half) * 1024 + (r % 16) * 64)
                                    as u32,
                                64,
                                0,
                                0,
                            ]
                        };
                    let as_row = x.sink.rows == 1 && q.rows > 1;
                    for (r, &[qr, _]) in rows_q.iter().enumerate() {
                        let r = r as u64;
                        for j in 0..nt {
                            for half in 0..2 {
                                gather.push(face(x.bias, qr, j, r, half, slot_at(at.bias, j)));
                            }
                        }
                        if !as_row {
                            gather.push(face(x.sink, qr, 0, r, 0, at.sink));
                            continue;
                        }
                        // A row: the 64-byte face row holding column `qr` into `lt` (free until
                        // the comparison), then that word into column 0 of row `r`.
                        let src = x.sink.tile(0, qr / 32);
                        let c = (qr % 32) as u64;
                        let staged = at.lt + TILE_DATA + r * 64;
                        gather.push([
                            op::READ,
                            src.channel().index() as u32,
                            (r % tt_isa::dram::PORTS as u64) as u32,
                            (src.offset() + TILE_DATA + (c / 16) * 1024) as u32,
                            staged as u32,
                            64,
                            0,
                            0,
                        ]);
                        gather.push([
                            op::COPY_WORDS,
                            (staged + (c % 16) * 4) as u32,
                            (at.sink + TILE_DATA + 4 * tt_isa::dm::face_index(r as usize, 0) as u64)
                                as u32,
                            1,
                            4,
                            4,
                            0,
                            0,
                        ]);
                    }
                }
                // The keys: `B` of the first product, its `A` already in L1.
                gather.extend([
                    [
                        record::GATHER,
                        gather_flags(false, true, kt)
                            | record::GATHER_A_RESIDENT
                            | b_format
                            | if unpack_b {
                                record::GATHER_B_UNPACK_TRANSPOSE
                            } else {
                                0
                            },
                        q_at as u32,
                        k_at as u32,
                        0,
                        1,
                        0,
                        nt as u32,
                    ],
                    // `A` is resident, so its reference is not read; it is the queries' (FP32),
                    // which agrees with `A`'s slot where the keys' (BF16) would not.
                    rq[0],
                    rq[1],
                    rk.encode()[0],
                    rk.encode()[1],
                ]);
                // The values: `B` of the last product, its `A` (`P`) already in L1.
                values.extend([
                    [
                        record::GATHER,
                        gather_flags(false, false, nt) | record::GATHER_A_RESIDENT | b_format,
                        t_at as u32,
                        v_at as u32,
                        0,
                        1,
                        0,
                        dvt as u32,
                    ],
                    rq[0],
                    rq[1],
                    rv.encode()[0],
                    rv.encode()[1],
                ]);
                // Each of the head's rows into its place in the result: row `or`, tile column
                // `oc / 32 + j`, two 64-byte face rows a tile; and into the twin of a one-row
                // result, if there is one, as `tensor::pack_row` lays the row out (tile `kk`'s
                // data row its row `kk`).
                let face_row =
                    |r: u64, half: u64| TILE_DATA + (2 * (r / 16) + half) * 1024 + (r % 16) * 64;
                for r in 0..m {
                    let [or, oc] = row_at(item.o, place.o_step, r);
                    for j in 0..dvt {
                        let kk = oc / 32 + j;
                        let src = o_at + j as u64 * TILE_SLOT;
                        let mut targets = vec![(out.tile(or / 32, kk), (or % 32) as u64)];
                        if let Some(twin) = twin {
                            targets.push((twin.tile(kk / 32, 0), (kk % 32) as u64));
                        }
                        for (dst, dr) in targets {
                            for half in 0..2u64 {
                                writes.push([
                                    op::WRITE,
                                    dst.channel().index() as u32,
                                    0,
                                    (dst.offset() + face_row(dr, half)) as u32,
                                    (src + face_row(r as u64, half)) as u32,
                                    64,
                                    0,
                                    0,
                                ]);
                            }
                        }
                    }
                }
            }
            // The mask, the same row for every head, once a unit: in its first job, between the
            // keys and the values, where a job of one head has always read it.
            if j < spread && !PROBE_SKIP_MASK.load(std::sync::atomic::Ordering::Relaxed) {
                gather.extend([
                    [
                        record::READ_RUN,
                        0,
                        nt as u32,
                        at.mask as u32,
                        0,
                        nt as u32,
                        0,
                        0,
                    ],
                    rmask.encode()[0],
                    rmask.encode()[1],
                ]);
            }
            gather.extend(values);
            if PROBE_SKIP_GATHERS.load(std::sync::atomic::Ordering::Relaxed) {
                gather.clear();
            }
            let stages = PROBE_STAGES.load(std::sync::atomic::Ordering::Relaxed);
            let steps: Vec<&Step> = steps
                .iter()
                .enumerate()
                .filter(|(s, _)| stages >> s & 1 != 0)
                .map(|(_, k)| k)
                .collect();
            let last = steps.len() - 1;
            let mut job = Vec::with_capacity(3 * steps.len());
            for (s, &kernel) in steps.iter().enumerate() {
                job.push(Step::List {
                    what: "attention rows gather",
                    entries: if s == 0 {
                        std::mem::take(&mut gather)
                    } else {
                        Vec::new()
                    },
                });
                job.push(kernel.clone());
                job.push(Step::List {
                    what: "attention rows scatter",
                    entries: if s == last {
                        std::mem::take(&mut writes)
                    } else {
                        Vec::new()
                    },
                });
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
        Ok(jobs)
    })();
    match result {
        Ok(jobs) => Ok(Work {
            desc: crate::graph::OpDesc::new(
                "attention_rows",
                [q, k, v, mask],
                [&out].into_iter().chain(twin),
            ),
            out,
            jobs,
        }),
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// One block of one key/value head for [`attention_partials`]: `q`, the first of its query rows
/// (row `r` at `q + [r, 0]`); `k` and `v`, the first of its block's keys and values; `c0`, the
/// block's first column in the bias and the mask; `o`, where its row `r` goes in the result,
/// `o + (r / t) stride + r % t` for the [`attention_partials`] call's `[t, stride]`; `row`, its
/// first row's mask row (row `r`'s is `(row + r) % mask rows`; with one mask row, zero); `block`,
/// with the call's `index`, the register (`0..32`) of the index tensor's row 0 naming the block of
/// `lb` positions the card reads (`record::GATHER_INDEXED`): `k` and `v` are then the head's block
/// 0 (its keys' and values' first row and column; the index's `bound` blocks from there lie in
/// them), and the bias and mask columns from `c0` the block's (the model's window coordinates).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockItem {
    pub q: [usize; 2],
    pub k: [usize; 2],
    pub v: [usize; 2],
    pub c0: usize,
    pub o: usize,
    pub row: usize,
    pub block: Option<u32>,
}

/// The columns of an [`attention_partials`] result past `dv`: the block's maximum `m` at column
/// `dv`, its sum `l` at `dv + 32` (each the first column of its own tile).
pub const PARTIALS_EXTRA: usize = 64;

/// Whether a partials job reads each row its own mask row (`Broadcast::None` in its programs): a
/// mask of more than one row, and in a job of face rows a mask of one too (each row reading row
/// 0), so that a decode step's jobs and a chunk's run the same programs (one cache's worth for
/// both: Inkling's chunk capture beside its step traces filled a unit's program cache with two
/// sets, run `1797364311`). A tile row's job broadcasts a one-row mask.
pub fn partials_row_mask(mask_rows: usize, tiled: bool) -> bool {
    mask_rows > 1 || !tiled
}

/// The rows a partials job's programs compute for its `m`: the matmul's live rows (8, 16 or 32),
/// so jobs of any `m` in one class share programs ([`partials_row_mask`]). Each row's arithmetic is
/// its own; rows past `m` are computed on what their slots hold and never written.
fn partials_rows(m: usize) -> usize {
    match LiveRows::for_rows(m) {
        LiveRows::Eight => 8,
        LiveRows::Sixteen => 16,
        _ => 32,
    }
}

/// The bound of a call's index (blocks), 0 without one.
fn bound_of(index: Option<(&DramTensor, usize)>) -> usize {
    index.map_or(0, |(_, bound)| bound)
}

/// `t`'s reference from `at` (whole tiles; `extent` inside it), its tile row taken into the
/// channels and bases so that `first` is the column's alone (`< ct`): tile `(i, j)` of the block is
/// where it is in `t`. A record that moves its `B` by whole blocks ([`record::GATHER_INDEXED`]'s
/// rows) checks `first` against one block; a head's block 0 is then its start, wherever the head
/// lies. Interleaved tensors only (tile `x` on channel `x % n` at slot `x / n`).
fn rebased_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<record::TensorRef> {
    let x = block_ref(t, at, extent, what)?;
    if x.col_tiles != 0 {
        return Err(shape_error(format!("{what}: laid by column")));
    }
    let n = x.n as u32;
    let ct = x.ct;
    let row_start = x.first - x.first % ct.max(1);
    let slot = match x.slot {
        0 => tt_isa::dm::TILE_SLOT as u32,
        s => s,
    };
    let mut y = x;
    for c in 0..n {
        let y_c = row_start % n + c;
        let from = (y_c % n) as usize;
        y.channels[c as usize] = x.channels[from];
        y.base[c as usize] = x.base[from] + (row_start / n + y_c / n) * slot;
    }
    y.first = x.first - row_start;
    Ok(y)
}

/// The most rounds (items of one key block) a partials job runs: its block read once for all.
pub const PARTIALS_MAX_ROUNDS: usize = 8;

/// [`attention_partials`]' rounds a job for `items` over `units`: as many as leave each unit at
/// least four jobs (the deal's balance), at most [`PARTIALS_MAX_ROUNDS`], at least one; or the
/// gate's override ([`probe_partials_rounds`]).
fn partials_rounds(items: usize, units: usize) -> usize {
    match PARTIALS_ROUNDS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => (items / (4 * units.max(1))).clamp(1, PARTIALS_MAX_ROUNDS),
        n => n,
    }
}

/// `items` in jobs: those that read one block of keys and values (the same `k`, `v`, columns and
/// chosen block), in order, at most `rounds` a job. Every item once.
fn rounds_of_a_block(items: &[BlockItem], rounds: usize) -> Vec<Vec<&BlockItem>> {
    type Key = ([usize; 2], [usize; 2], usize, Option<u32>);
    let mut groups: Vec<Vec<&BlockItem>> = Vec::new();
    let mut open: std::collections::HashMap<Key, usize> = std::collections::HashMap::new();
    for item in items {
        let key: Key = (item.k, item.v, item.c0, item.block);
        match open.get(&key) {
            Some(&g) if groups[g].len() < rounds.max(1) => groups[g].push(item),
            _ => {
                open.insert(key, groups.len());
                groups.push(vec![item]);
            }
        }
    }
    groups
}

/// The last [`attention_partials`]' items (high half) and jobs (low half), for a gate.
static PARTIALS_LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The last [`attention_partials`] built in this process: its items and its jobs. Dev-facing.
#[doc(hidden)]
pub fn probe_partials_last() -> (usize, usize) {
    let x = PARTIALS_LAST.load(std::sync::atomic::Ordering::Relaxed);
    ((x >> 32) as usize, (x & 0xffff_ffff) as usize)
}

/// [`probe_partials_rounds`]' override, 0 for none.
static PARTIALS_ROUNDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Fix [`attention_partials`]' rounds a job (`None`: its own rule again), for a gate that compares
/// one round a job with several. Dev-facing.
#[doc(hidden)]
pub fn probe_partials_rounds(rounds: Option<usize>) {
    PARTIALS_ROUNDS.store(rounds.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// A flash-style attention's block part, as one op: for each item, a key/value head's `m` query
/// rows against one block of `lb` keys (`Softmax::BiasPartials`): `s = q K_b^T * scale + bias_b`,
/// masked; `m_b = max(max_dim(s), -f32::MAX)`; `p = exp(s - m_b)`; `l_b = sum(p)`; `o_b = p V_b`.
/// The result is `[rows, dv + PARTIALS_EXTRA]`: row `r` of item `i` at row
/// `i.o + (r / t) stride + r % t` ([`BlockItem`]), its `o_b` in columns `0..dv`, `m_b` at column `dv`
/// and `l_b` at column `dv + 32`; the rest of each row is undefined. `bias` is `[q rows, l]`, row
/// for row with `q`; `mask` one `[1, l]` row for every query row, or `[n t, l]`, a job's row `r`
/// its row `(item.row + r) % (n t)` (a chunk's causal rows, or every query row's own mask: `true`
/// not attended). Each item a
/// job, dealt over `units`. Bit for bit `tt_models::attention_sinks::attention_sinks_flash`'s block
/// part, under the same refusals as [`attention_rows`]' bias and sinks.
#[allow(clippy::too_many_arguments)]
pub fn attention_partials(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    bias: &DramTensor,
    items: &[BlockItem],
    index: Option<(&DramTensor, usize)>,
    [m, d, lb, dv]: [usize; 4],
    [t, stride]: [usize; 2],
    rows: usize,
    scale: f32,
    fidelity: Fidelity,
    units: usize,
) -> Result<Work> {
    // A job a whole tile row: its rows on a tile in the queries, the bias, the mask and the result.
    let tiled = m == 32
        && t % 32 == 0
        && items
            .iter()
            .all(|i| i.q[0] % 32 == 0 && i.o % 32 == 0 && (mask.rows == 1 || i.row % 32 == 0));
    let row_mask = partials_row_mask(mask.rows, tiled);
    let softmax = Softmax::BiasPartials { row_mask, tiled };
    q.expect("attention partials' queries", Elem::F32)?;
    bias.expect("attention partials' bias", Elem::F32)?;
    v.expect("attention partials' values", k.elem)?;
    mask.expect("attention partials' mask", Elem::Bool)?;
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| shape_error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    let l = mask.cols;
    if items.is_empty()
        || t == 0
        || (m % t != 0 && t % m != 0)
        || (mask.rows != 1 && mask.rows % t != 0)
        || [bias.rows, bias.cols] != [q.rows, l]
        || !fits_with([m, d, lb, dv], 0, k.elem, softmax)
    {
        return Err(shape_error(format!(
            "{} blocks of [{m}, {d}] rows over {lb} of {l} keys ({t} a head), a [{}, {}] bias",
            items.len(),
            bias.rows,
            bias.cols
        )));
    }
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let out_row = |item: &BlockItem, r: usize| item.o + (r / t) * stride + r % t;
    if let Some((ix, _)) = index {
        ix.expect("an attention's block index", Elem::I32)?;
    }
    for item in items {
        let bad_q = item.q[1] != 0 || item.q[0] + m > q.rows;
        let bad_c = item.c0 % 32 != 0 || item.c0 + lb > l;
        let bad_o = (0..m).any(|r| out_row(item, r) >= rows);
        // A job of fewer rows than a head's lies inside one head (its result rows one run).
        let bad_r = (m < t && item.o % t + m > t) || item.row >= mask.rows;
        // A block the card chooses: register `0..32` of an I32 index, from row 0 of a position-major
        // cache whose `bound` blocks all lie in its tensors.
        let bad_i = item.block.is_some_and(|r| match index {
            Some((ix, bound)) => {
                r >= 32
                    || r as usize >= ix.cols
                    || bound == 0
                    || lb % 32 != 0
                    || item.k[0] % 32 != 0
                    || item.v[0] % 32 != 0
                    || item.k[0] + bound * lb > k.rows
                    || item.v[0] + bound * lb > v.rows
            }
            None => true,
        });
        if bad_q || bad_c || bad_o || bad_r || bad_i {
            return Err(shape_error(format!("block {item:?}")));
        }
    }
    let mut written: Vec<usize> = items
        .iter()
        .flat_map(|item| (0..m).map(move |r| out_row(item, r)))
        .collect();
    written.sort_unstable();
    if written.windows(2).any(|w| w[0] == w[1]) {
        return Err(shape_error("two blocks' rows written to one row"));
    }
    let out = DramTensor::alloc(alloc, rows, dv + PARTIALS_EXTRA)?;
    let result = (|| {
        let rq = q.tensor_ref().encode();
        let steps = kernels(
            [kt, nt, dvt],
            1,
            partials_rows(m),
            scale,
            route,
            fidelity,
            true,
            softmax,
        )?;
        let at = plan_slots([kt, nt, dvt], 1, route.b_slot(), softmax)
            .ok_or_else(|| shape_error("the job does not fit L1"))?;
        let face_row = |r: u64, half: u64| TILE_DATA + (2 * (r / 16) + half) * 1024 + (r % 16) * 64;
        // A row's 64-byte face row `half` of tile `(row / 32, col)` of `src` into row `r` of `at`.
        let read_face = |src: &DramTensor, row: usize, col: usize, r: u64, half: u64, at: u64| {
            let tile = src.tile(row / 32, col);
            [
                op::READ,
                tile.channel().index() as u32,
                ((r + half) % tt_isa::dram::PORTS as u64) as u32,
                (tile.offset() + face_row((row % 32) as u64, half)) as u32,
                (at + face_row(r, half)) as u32,
                64,
                0,
                0,
            ]
        };
        // One round of a job: an item's reads, its kernels and its writes. `with_kv`: the round
        // that reads the block's keys and values; a later round of the same block finds them in
        // their slots, which nothing between writes.
        let round = |item: &BlockItem, with_kv: bool| -> Result<Vec<Step>> {
            let mut gather = Vec::with_capacity(if tiled { 32 } else { 2 * m * (kt + nt) + 16 });
            // A tile row: the query tiles, the block's bias and mask tiles, whole.
            let run = |x: &DramTensor, at_: [usize; 2], extent: [usize; 2], slot: u64, what| {
                let r = block_ref(x, at_, extent, what)?;
                let n = (extent[1] / 32) as u32;
                Ok::<_, TensorError>([
                    [record::READ_RUN, 0, n, slot as u32, 0, n, 0, 0],
                    r.encode()[0],
                    r.encode()[1],
                ])
            };
            if tiled {
                gather.extend(run(q, item.q, [32, d], at.q, "a tile row of queries")?);
                gather.extend(run(
                    bias,
                    [item.q[0], item.c0],
                    [32, lb],
                    at.bias,
                    "a block's bias",
                )?);
                if row_mask {
                    gather.extend(run(
                        mask,
                        [item.row, item.c0],
                        [32, lb],
                        at.mask,
                        "a block's mask",
                    )?);
                }
            }
            // The query rows and the block's bias rows, into rows `0..m` of their slots.
            for r in (0..m).filter(|_| !tiled) {
                let row = item.q[0] + r;
                for kk in 0..kt {
                    for half in 0..2 {
                        gather.push(read_face(q, row, kk, r as u64, half, slot_at(at.q, kk)));
                    }
                }
                for j in 0..nt {
                    for half in 0..2 {
                        let col = item.c0 / 32 + j;
                        gather.push(read_face(
                            bias,
                            row,
                            col,
                            r as u64,
                            half,
                            slot_at(at.bias, j),
                        ));
                    }
                }
            }
            // The mask: one row for every row, a run of whole tiles; or each row's own (row `r`
            // its row `r % t`), as the bias is read.
            if tiled && row_mask {
                // Read whole above.
            } else if row_mask {
                for r in 0..m {
                    for j in 0..nt {
                        for half in 0..2 {
                            let col = item.c0 / 32 + j;
                            let at_j = slot_at(at.mask, j);
                            let mr = (item.row + r) % mask.rows;
                            gather.push(read_face(mask, mr, col, r as u64, half, at_j));
                        }
                    }
                }
            } else {
                let rmask = block_ref(mask, [0, item.c0], [1, lb], "a block's mask")?;
                gather.extend([
                    [
                        record::READ_RUN,
                        0,
                        nt as u32,
                        at.mask as u32,
                        0,
                        nt as u32,
                        0,
                        0,
                    ],
                    rmask.encode()[0],
                    rmask.encode()[1],
                ]);
            }
            // Chosen by the card, the references start at the head's block 0 (its tile row taken
            // into the bases): the record moves them down by whole blocks from there.
            if with_kv {
                let (rk, rv) = match item.block {
                    Some(_) => (
                        rebased_ref(k, item.k, [bound_of(index) * lb, d], "a head's keys")?,
                        rebased_ref(v, item.v, [bound_of(index) * lb, dv], "a head's values")?,
                    ),
                    None => (
                        block_ref(k, item.k, [lb, d], "a block's keys")?,
                        block_ref(v, item.v, [lb, dv], "a block's values")?,
                    ),
                };
                let first_kv = gather.len();
                gather.extend([
                    [
                        record::GATHER,
                        1 << 1
                            | (kt as u32) << 8
                            | record::GATHER_A_RESIDENT
                            | b_format
                            | record::GATHER_B_UNPACK_TRANSPOSE,
                        at.q as u32,
                        at.k as u32,
                        0,
                        1,
                        0,
                        nt as u32,
                    ],
                    rq[0],
                    rq[1],
                    rk.encode()[0],
                    rk.encode()[1],
                    [
                        record::GATHER,
                        (nt as u32) << 8 | record::GATHER_A_RESIDENT | b_format,
                        at.s as u32,
                        at.v as u32,
                        0,
                        1,
                        0,
                        dvt as u32,
                    ],
                    rq[0],
                    rq[1],
                    rv.encode()[0],
                    rv.encode()[1],
                ]);
                // The block the card chooses: the index tile read into the sink's slot (unused by the
                // partials) before the two gathers, each then a `GATHER_INDEXED` moving its `B` down
                // `v` blocks of `lb / 32` tile rows (the keys transposed by the unpacker).
                if let (Some(r), Some((ix, bound))) = (item.block, index) {
                    let refs = ix.tensor_ref().encode();
                    let read = [
                        [
                            record::READ_RUN,
                            0,
                            1,
                            at.sink as u32,
                            0,
                            ix.grid()[1] as u32,
                            0,
                            0,
                        ],
                        refs[0],
                        refs[1],
                    ];
                    let tail = gather.split_off(first_kv);
                    gather.extend(read);
                    for rec in tail.chunks(5) {
                        let mut rec = rec.to_vec();
                        rec[0][0] = record::GATHER_INDEXED;
                        rec.push([
                            at.sink as u32,
                            r,
                            (lb / 32) as u32,
                            bound as u32,
                            record::GATHER_INDEXED_ROWS,
                            0,
                            0,
                            0,
                        ]);
                        gather.extend(rec);
                    }
                }
            }
            // Each row's `o_b` (`dvt` tiles), then `m_b` and `l_b` (the left face row of their
            // tiles: column 0 is the value, every column of the row holds it).
            let mut writes = Vec::with_capacity(if tiled { 9 } else { 2 * m * (dvt + 2) });
            if tiled {
                // Rows `o..o + 32`, a tile row of the result: `o_b`'s tiles, then `m_b`'s and `l_b`'s.
                for (src, col, n) in [(at.o, 0, dvt), (at.max, dvt, 1), (at.sum, dvt + 1, 1)] {
                    let x = block_ref(&out, [item.o, 32 * col], [32, 32 * n], "a tile row out")?;
                    writes.extend([
                        [record::WRITE_RUN, 0, n as u32, src as u32, 0, 0, 0, 0],
                        x.encode()[0],
                        x.encode()[1],
                    ]);
                }
            }
            for r in (0..m).filter(|_| !tiled) {
                let or = out_row(item, r);
                let sources = (0..dvt)
                    .map(|j| (slot_at(at.o, j), j, 2))
                    .chain([(at.max, dvt, 1), (at.sum, dvt + 1, 1)]);
                for (src, col, halves) in sources {
                    let dst = out.tile(or / 32, col);
                    for half in 0..halves {
                        writes.push([
                            op::WRITE,
                            dst.channel().index() as u32,
                            0,
                            (dst.offset() + face_row((or % 32) as u64, half)) as u32,
                            (src + face_row(r as u64, half)) as u32,
                            64,
                            0,
                            0,
                        ]);
                    }
                }
            }
            let last = steps.len() - 1;
            let mut job = Vec::with_capacity(3 * steps.len());
            for (s, kernel) in steps.iter().enumerate() {
                job.push(Step::List {
                    what: "attention partials gather",
                    entries: if s == 0 {
                        std::mem::take(&mut gather)
                    } else {
                        Vec::new()
                    },
                });
                job.push(kernel.clone());
                job.push(Step::List {
                    what: "attention partials scatter",
                    entries: if s == last {
                        std::mem::take(&mut writes)
                    } else {
                        Vec::new()
                    },
                });
            }
            Ok(job)
        };
        // The items that read one block of keys and values (the same `k`, `v`, columns and chosen
        // block), in order, up to `rounds` a job: the block is read once a job, not once an item.
        // A chunk's query rows are many tile rows a key/value head (Qwen4's 1,024-row chunk at
        // eight groups, 256), each of which read the block again as a job of its own (screen
        // `1797872768`: read-bound at ~2.6 GB/s a unit).
        let groups = rounds_of_a_block(items, partials_rounds(items.len(), units));
        PARTIALS_LAST.store(
            (items.len() as u64) << 32 | groups.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut jobs = Vec::with_capacity(groups.len());
        for group in groups {
            let mut job = Vec::new();
            for (n, item) in group.into_iter().enumerate() {
                job.extend(round(item, n == 0)?);
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
        Ok(jobs)
    })();
    match result {
        Ok(jobs) => Ok(Work {
            desc: crate::graph::OpDesc::new(
                "attention_partials",
                [q, k, v, mask, bias]
                    .into_iter()
                    .chain(index.map(|(ix, _)| ix)),
                [&out],
            ),
            out,
            jobs,
        }),
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// [`Softmax::Online`]'s steps as `build_kernels` lays them: the block's part (`0..part`), the
/// combine of parity `p` (`part + p combine..`, `combine` long), the state's start (`init..`, 3
/// long), the result from parity `p` (`result[p]..`, 2 long).
struct OnlineSteps {
    part: usize,
    combine: usize,
    init: usize,
    result: [usize; 2],
    /// The state's start in parity 1 (3 long), for a chain whose first blocks may be skipped.
    init1: usize,
}

/// The online steps' SFPU trim, bit for bit (`docs/learnings/performance-log.md`, the online
/// attention's SFPU trim), always taken: (E) the scale folded into the queries, once a chain, where
/// it is a power of two (`(q s) k = (q k) s` exactly), so a block has no scale step; (A) the
/// combine's column steps (`M`'s merge, its two exponentials, `L`'s update) computed in column 0
/// alone, which is all their readers read ([`crate::sfpu::with_col0`]); (B1) the exponentials of
/// the scores less their maximum and of `M - M'`, `m_b - M'`, whose arguments are never positive
/// or NaN, with the lower range check alone ([`crate::sfpu::ops::with_nonpositive_exp`]); and `a`
/// and `c` made whole tiles where they are computed (column 0 copied into every column, once a
/// head), so the `O` rescale and `L`'s update hold each head's tile over its run instead of
/// copying the column out again tile by tile.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct OnlineTrim {
    /// The scale is a power of two, so it folds into the queries (E).
    fold_scale: bool,
    /// The gate's negative controls (**results wrong**, [`probe_attn_trim_wrong`]): the `O`
    /// rescale, whose every column is read, computed in column 0 alone (`wrong`); the `O` rescale
    /// by the first head's `c` for every head (`wrong_head`).
    wrong: bool,
    wrong_head: bool,
}

/// [`probe_attn_trim_wrong`]'s setting: 0 none, 1 `wrong`, 2 `wrong_head`.
static ATTN_TRIM_WRONG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The trim's negative controls for a gate (**results wrong**): 0 none (the default), 1 the `O`
/// rescale in column 0 alone, 2 the `O` rescale by the first head's `c` for every head.
#[doc(hidden)]
pub fn probe_attn_trim_wrong(mode: u8) {
    ATTN_TRIM_WRONG.store(mode.min(2), std::sync::atomic::Ordering::Relaxed);
}

/// The trim the online steps take for `scale`: the fold only for a power of two.
fn online_trim(scale: f32) -> OnlineTrim {
    let wrong = ATTN_TRIM_WRONG.load(std::sync::atomic::Ordering::Relaxed);
    OnlineTrim {
        fold_scale: scale.is_normal() && scale.to_bits() & 0x007f_ffff == 0,
        wrong: wrong == 1,
        wrong_head: wrong == 2,
    }
}

const ONLINE_STEPS: OnlineSteps = OnlineSteps {
    part: 7,
    combine: 10,
    init: 27,
    result: [30, 32],
    init1: 34,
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

/// Block jobs [`attention_online`] has gated on dead-block counts in this process (a gate's proof).
static ONLINE_GATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[doc(hidden)]
pub fn online_gated_jobs() -> u64 {
    ONLINE_GATED.load(std::sync::atomic::Ordering::Relaxed)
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

/// A flash-style attention's whole rows as one op (`Softmax::Online`): for each chain, its `g`
/// heads' tile rows against its blocks in order on one unit, each block a job that reads the
/// block's keys, values and mask once for all `g` heads and folds it into a running maximum, sum
/// and output kept in L1; the last writes `O / L`, each head's 32 rows of `dv` (F32) at its `o`.
/// The queries are read by a chain's first job and stay. `mask` is Bool, one row (every row's) or
/// a row a position from the chains' `row`; `k` and `v` F32 or BF16 (read as they lie).
///
/// With `dead` (`[rows, 1]` I32, a row a position, its value the count of the key blocks past the
/// row's position: `nb - 1 - floor(pos / lb)`, at least 0, `nb` the mask's blocks), each chain takes
/// its blocks in descending order with its state started in both parities, reads its tile row's
/// count (its last row's, the fewest) in its first job, and gates every later batch of a block
/// `c` (`tensor::gate_triples`, `tt_isa::dm::op::SKIP_IF`) on it with bound `nb - c`: a block past
/// every row's position is skipped whole (its reads and its kernels' bodies), which is exact for any
/// mask that holds the causal one (a block so skipped is fully masked for every row), whatever
/// else it masks. Its jobs that write (a chain's or a piece's last) run. Another association of
/// the combine (the performance contract's). Row masks only.
#[allow(clippy::too_many_arguments)]
pub fn attention_online(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    chains: &[OnlineChain],
    partials: Option<&DramTensor>,
    dead: Option<&DramTensor>,
    [d, lb, dv]: [usize; 3],
    rows: usize,
    scale: f32,
    fidelity: Fidelity,
    units: usize,
) -> Result<Work> {
    let g = chains.first().map_or(0, |c| c.q.len());
    let row_mask = mask.rows > 1;
    let softmax = Softmax::Online { row_mask };
    q.expect("an online attention's queries", Elem::F32)?;
    v.expect("an online attention's values", k.elem)?;
    mask.expect("an online attention's mask", Elem::Bool)?;
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| shape_error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    let l = mask.cols;
    if g == 0 || !online_fits([d, lb, dv], g, k.elem) || q.cols != d {
        return Err(shape_error(format!(
            "{} chains of {g} heads of {d} over blocks of {lb} keys, values of {dv}",
            chains.len()
        )));
    }
    if let Some(dead) = dead {
        dead.expect("an online attention's dead-block counts", Elem::I32)?;
        if !row_mask || dead.cols != 1 || dead.rows != mask.rows || l % lb != 0 {
            return Err(shape_error(format!(
                "dead-block counts [{}, {}] for a mask of [{}, {l}] in blocks of {lb}: a row each, a row mask",
                dead.rows, dead.cols, mask.rows
            )));
        }
    }
    let tile_row = |x: usize, n: usize| x % 32 == 0 && x + 32 <= n;
    for c in chains {
        let bad = c.q.len() != g
            || c.o.len() != g
            || c.blocks.is_empty()
            || c.q.iter().any(|&r| !tile_row(r, q.rows))
            || c.o.iter().any(|&r| !tile_row(r, rows))
            || (row_mask && !tile_row(c.row, mask.rows))
            || c.partial.is_some_and(|pi| {
                partials.is_none_or(|p| {
                    p.elem != Elem::F32
                        || p.cols != online_partial_cols(dv)
                        || (pi + 1) * g * 32 > p.rows
                })
            })
            || c.blocks.iter().any(|&c0| {
                c0 % 32 != 0
                    || c0 + lb > l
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
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let out = DramTensor::alloc(alloc, rows, dv)?;
    let result = (|| {
        let rq = q.tensor_ref().encode();
        let steps = kernels([kt, nt, dvt], g, 32, scale, route, fidelity, true, softmax)?;
        let folded = online_trim(scale).fold_scale;
        let at = plan_slots([kt, nt, dvt], g, route.b_slot(), softmax)
            .ok_or_else(|| shape_error("the job does not fit L1"))?;
        let run = |x: &DramTensor, at_: [usize; 2], extent: [usize; 2], slot: u64, what| {
            let r = block_ref(x, at_, extent, what)?;
            let n = (extent[1] / 32) as u32;
            Ok::<_, TensorError>([
                [record::READ_RUN, 0, n, slot as u32, 0, n, 0, 0],
                r.encode()[0],
                r.encode()[1],
            ])
        };
        let OnlineSteps {
            part,
            combine,
            init,
            result,
            init1,
        } = ONLINE_STEPS;
        // Each chain's jobs in order on one unit (job `j` runs on unit `j % units`), the chains
        // dealt over the units in turn; a unit with fewer, empty jobs.
        let units = units.max(1);
        let mut per_unit: Vec<Vec<crate::tensor::Job>> = vec![Vec::new(); units];
        for (n, chain) in chains.iter().enumerate() {
            let nb = chain.blocks.len();
            // With dead-block counts, a chain's blocks in descending order: those it skips are
            // its first, and every later one live.
            let order: Vec<usize> = match dead {
                Some(_) => chain.blocks.iter().rev().copied().collect(),
                None => chain.blocks.clone(),
            };
            for (b, &c0) in order.iter().enumerate() {
                // The job's first batch reads a chain's queries (and its tile row's dead count); the
                // batch of its first product reads the block (`data`).
                let mut gather = Vec::with_capacity(4 * g);
                if b == 0 {
                    for (i, &r) in chain.q.iter().enumerate() {
                        gather.extend(run(
                            q,
                            [r, 0],
                            [32, d],
                            slot_at(at.q, i * kt),
                            "a head's tile row of queries",
                        )?);
                    }
                    if let Some(dead) = dead {
                        // Tile `row / 32` of the `[rows, 1]` counts: one column of tiles.
                        let r = dead.tensor_ref().encode();
                        gather.extend([
                            [
                                record::READ_RUN,
                                (chain.row / 32) as u32,
                                1,
                                at.dead as u32,
                                0,
                                1,
                                0,
                                0,
                            ],
                            r[0],
                            r[1],
                        ]);
                    }
                }
                let mut data = Vec::with_capacity(16);
                data.extend(if row_mask {
                    run(mask, [chain.row, c0], [32, lb], at.mask, "a block's mask")?
                } else {
                    run(mask, [0, c0], [1, lb], at.mask, "a block's mask row")?
                });
                let rk = block_ref(k, [chain.k[0] + c0, chain.k[1]], [lb, d], "a block's keys")?;
                let rv = block_ref(
                    v,
                    [chain.v[0] + c0, chain.v[1]],
                    [lb, dv],
                    "a block's values",
                )?;
                data.extend([
                    [
                        record::GATHER,
                        1 << 1
                            | (kt as u32) << 8
                            | record::GATHER_A_RESIDENT
                            | b_format
                            | record::GATHER_B_UNPACK_TRANSPOSE,
                        at.q as u32,
                        at.k as u32,
                        0,
                        1,
                        0,
                        nt as u32,
                    ],
                    rq[0],
                    rq[1],
                    rk.encode()[0],
                    rk.encode()[1],
                    [
                        record::GATHER,
                        (nt as u32) << 8 | record::GATHER_A_RESIDENT | b_format,
                        at.s as u32,
                        at.v as u32,
                        0,
                        1,
                        0,
                        dvt as u32,
                    ],
                    rq[0],
                    rq[1],
                    rv.encode()[0],
                    rv.encode()[1],
                ]);
                let mut writes = Vec::new();
                if b + 1 == nb {
                    if let (Some(pi), Some(p)) = (chain.partial, partials) {
                        // A piece: its state from the parity its last combine left, each head's
                        // `O` (`dvt` tiles), `L` and `M` (a tile each) on its tile row.
                        let s = nb % 2;
                        for i in 0..g {
                            let row = (pi * g + i) * 32;
                            for (slot, col, tiles) in [
                                (slot_at(at.os[s], i * dvt), 0, dvt),
                                (slot_at(at.ls[s], i), dv, 1),
                                (slot_at(at.mm[s], i), dv + 32, 1),
                            ] {
                                let x =
                                    block_ref(p, [row, col], [32, tiles * 32], "a piece's state")?;
                                writes.extend([
                                    [record::WRITE_RUN, 0, tiles as u32, slot as u32, 0, 0, 0, 0],
                                    x.encode()[0],
                                    x.encode()[1],
                                ]);
                            }
                        }
                    }
                    let whole = chain.partial.is_none();
                    for (i, &r) in chain.o.iter().enumerate().filter(|_| whole) {
                        let x = block_ref(&out, [r, 0], [32, dv], "a head's tile row out")?;
                        writes.extend([
                            [
                                record::WRITE_RUN,
                                0,
                                dvt as u32,
                                slot_at(at.s, i * dvt) as u32,
                                0,
                                0,
                                0,
                                0,
                            ],
                            x.encode()[0],
                            x.encode()[1],
                        ]);
                    }
                }
                // The state started on the first block; each block's part, then the combine of
                // its parity; after the last, the result from the parity it left.
                let p = b % 2;
                let mut chosen: Vec<&Step> = Vec::new();
                if b == 0 {
                    chosen.extend(&steps[init..init + 3]);
                    if dead.is_some() {
                        // The state in parity 1 too: a first live block may read either.
                        chosen.extend(&steps[init1..init1 + 3]);
                    }
                    if folded {
                        // The queries scaled once, before the chain's first products.
                        chosen.push(&steps[1]);
                    }
                }
                // The block's first product: from here the job reads and computes the block.
                let first_product = chosen.len();
                // Folded, the part has no scale step.
                chosen.extend(
                    steps[..part]
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !(folded && i == 1))
                        .map(|(_, s)| s),
                );
                chosen.extend(&steps[part + p * combine..part + (p + 1) * combine]);
                if b + 1 == nb && chain.partial.is_none() {
                    let r = result[nb % 2];
                    chosen.extend(&steps[r..r + 2]);
                }
                let last = chosen.len() - 1;
                let batches = chosen.len();
                let writes_any = !writes.is_empty();
                let mut job = Vec::with_capacity(3 * chosen.len());
                for (s, kernel) in chosen.into_iter().enumerate() {
                    let mut entries = Vec::new();
                    if s == 0 {
                        entries.append(&mut gather);
                    }
                    if s == first_product {
                        entries.append(&mut data);
                    }
                    job.push(Step::List {
                        what: "online attention gather",
                        entries,
                    });
                    job.push(kernel.clone());
                    job.push(Step::List {
                        what: "online attention scatter",
                        entries: if s == last {
                            std::mem::take(&mut writes)
                        } else {
                            Vec::new()
                        },
                    });
                }
                crate::tensor::share_semaphore_init(&mut job);
                // A block past every row's position (its tile row's count at least `nb - c`) skips
                // its reads and kernels from its first product on; a job that writes runs.
                if let (Some(_), false) = (dead, writes_any) {
                    let blocks = (l / lb) as u32;
                    let gate = crate::tensor::Gate {
                        at: at.dead + TILE_DATA + 4 * tt_isa::dm::face_index(31, 0) as u64,
                        bound: blocks - (c0 / lb) as u32,
                    };
                    crate::tensor::gate_triples(&mut job, first_product..batches, gate)?;
                    ONLINE_GATED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                per_unit[n % units].push(job);
            }
        }
        let depth = per_unit.iter().map(Vec::len).max().unwrap_or(0);
        let mut laid: Vec<crate::tensor::Job> = vec![Vec::new(); depth * units];
        for (u, js) in per_unit.into_iter().enumerate() {
            for (r, job) in js.into_iter().enumerate() {
                laid[r * units + u] = job;
            }
        }
        Ok(laid)
    })();
    match result {
        Ok(jobs) => Ok(Work {
            desc: match partials {
                Some(p) => {
                    crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out, p])
                }
                None => crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out]),
            },
            out,
            jobs,
        }),
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// The pieces of split chains ([`OnlineChain::partial`]) combined, each [`OnlineMerge`] on one unit:
/// the first piece's state (`O`, `L`, `M`) read as the running state, each next piece's as a
/// block's (`o_b`, `l_b`, `m_b`) and folded in by [`attention_online`]'s own combine steps, in the
/// chain's block order; the last writes `O / L` at each head's `o` in `out`, in place (the rows
/// [`attention_online`] left to the pieces). The same steps as a whole chain's, in another
/// association: [`Softmax::Online`]'s performance contract (ADR 0008), each block's weight through
/// at most as many exponentials and roundings as along the whole chain.
#[allow(clippy::too_many_arguments)]
pub fn attention_online_merge(
    partials: &DramTensor,
    out: &DramTensor,
    merges: &[OnlineMerge],
    g: usize,
    kv: Elem,
    [d, lb, dv]: [usize; 3],
    scale: f32,
    fidelity: Fidelity,
    units: usize,
) -> Result<(Vec<crate::tensor::Job>, crate::graph::OpDesc)> {
    partials.expect("an online attention's pieces", Elem::F32)?;
    out.expect("an online attention's result", Elem::F32)?;
    let route = kv_route(kv).ok_or_else(|| shape_error(format!("keys and values of {kv:?}")))?;
    let softmax = Softmax::Online { row_mask: true };
    let tile_row = |x: usize, n: usize| x % 32 == 0 && x + 32 <= n;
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
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let steps = kernels([kt, nt, dvt], g, 32, scale, route, fidelity, true, softmax)?;
    let at = plan_slots([kt, nt, dvt], g, route.b_slot(), softmax)
        .ok_or_else(|| shape_error("the job does not fit L1"))?;
    let OnlineSteps {
        part,
        combine,
        result,
        ..
    } = ONLINE_STEPS;
    // A piece's state, head by head: `O` into `o` (`dvt` slots a head), `L` into `l`, `M` into `m`.
    let state = |piece: usize, [o, l, m]: [u64; 3]| -> Result<Vec<[u32; 8]>> {
        let mut entries = Vec::new();
        for i in 0..g {
            let row = (piece * g + i) * 32;
            for (slot, col, tiles) in [
                (slot_at(o, i * dvt), 0, dvt),
                (slot_at(l, i), dv, 1),
                (slot_at(m, i), dv + 32, 1),
            ] {
                let r = block_ref(partials, [row, col], [32, tiles * 32], "a piece's state")?;
                let n = tiles as u32;
                entries.extend([
                    [record::READ_RUN, 0, n, slot as u32, 0, n, 0, 0],
                    r.encode()[0],
                    r.encode()[1],
                ]);
            }
        }
        Ok(entries)
    };
    let units = units.max(1);
    let mut per_unit: Vec<Vec<crate::tensor::Job>> = vec![Vec::new(); units];
    for (n, merge) in merges.iter().enumerate() {
        let pieces: &[usize] = if merge_drop_last() {
            &merge.pieces[..merge.pieces.len() - 1]
        } else {
            &merge.pieces
        };
        let folds = pieces.len() - 1;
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
                for (i, &row) in merge.o.iter().enumerate() {
                    let x = block_ref(out, [row, 0], [32, dv], "a head's tile row out")?;
                    writes.extend([
                        [
                            record::WRITE_RUN,
                            0,
                            dvt as u32,
                            slot_at(at.s, i * dvt) as u32,
                            0,
                            0,
                            0,
                            0,
                        ],
                        x.encode()[0],
                        x.encode()[1],
                    ]);
                }
            }
            let last = chosen.len() - 1;
            let mut job = Vec::with_capacity(3 * chosen.len());
            for (s, kernel) in chosen.into_iter().enumerate() {
                job.push(Step::List {
                    what: "online attention merge gather",
                    entries: if s == 0 {
                        std::mem::take(&mut gather)
                    } else {
                        Vec::new()
                    },
                });
                job.push(kernel.clone());
                job.push(Step::List {
                    what: "online attention merge scatter",
                    entries: if s == last {
                        std::mem::take(&mut writes)
                    } else {
                        Vec::new()
                    },
                });
            }
            crate::tensor::share_semaphore_init(&mut job);
            per_unit[n % units].push(job);
        }
    }
    ONLINE_MERGES.fetch_add(merges.len(), std::sync::atomic::Ordering::Relaxed);
    let depth = per_unit.iter().map(Vec::len).max().unwrap_or(0);
    let mut laid: Vec<crate::tensor::Job> = vec![Vec::new(); depth * units];
    for (u, js) in per_unit.into_iter().enumerate() {
        for (r, job) in js.into_iter().enumerate() {
            laid[r * units + u] = job;
        }
    }
    let desc = crate::graph::OpDesc::new("attention_online merge", [partials, out], [out]);
    Ok((laid, desc))
}

#[cfg(test)]
mod deal_tests {
    use super::deal;

    /// Each unit's heads as the session's round robin gives them jobs.
    fn per_unit(heads: usize, units: usize, per_job: usize) -> Vec<Vec<usize>> {
        let jobs = deal(heads, units, per_job);
        let spread = units.min(jobs.len()).max(1);
        let mut got = vec![Vec::new(); spread];
        for (j, job) in jobs.iter().enumerate() {
            assert!(!job.is_empty() && job.len() <= per_job, "job {j}: {job:?}");
            got[j % spread].extend(job);
        }
        got
    }

    #[test]
    fn no_unit_runs_more_than_its_even_share() {
        for heads in [
            1usize, 31, 32, 119, 120, 121, 205, 256, 480, 512, 1000, 1024,
        ] {
            for per_job in 1..=16 {
                let got = per_unit(heads, 120, per_job);
                let mut all: Vec<usize> = got.iter().flatten().copied().collect();
                all.sort_unstable();
                assert_eq!(
                    all,
                    (0..heads).collect::<Vec<_>>(),
                    "{heads} heads, {per_job}"
                );
                let most = got.iter().map(Vec::len).max().unwrap();
                assert_eq!(most, heads.div_ceil(120), "{heads} heads, {per_job} a job");
            }
        }
    }

    #[test]
    fn every_unit_runs_as_many_jobs_and_a_job_s_heads_are_neighbours() {
        for (heads, per_job) in [
            (256usize, 2usize),
            (1024, 2),
            (1024, 4),
            (1024, 8),
            (1024, 13),
        ] {
            let jobs = deal(heads, 120, per_job);
            assert_eq!(
                jobs.len() % 120,
                0,
                "{heads} heads, {per_job} a job: whole rounds"
            );
            for job in &jobs {
                assert!(job.windows(2).all(|w| w[1] == w[0] + 1), "{job:?}");
            }
        }
        // Batch 8 at 512 positions: 16 units with 3 heads, spread, not the first 16.
        let got = per_unit(256, 120, 2);
        let three: Vec<usize> = (0..120).filter(|&u| got[u].len() == 3).collect();
        assert_eq!(three.len(), 16);
        assert!(three.windows(2).all(|w| w[1] - w[0] >= 7), "{three:?}");
    }

    #[test]
    fn one_head_a_job_keeps_the_old_order() {
        assert_eq!(
            deal(250, 120, 1),
            (0..250).map(|h| vec![h]).collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod rounds_tests {
    use super::{partials_rounds, rounds_of_a_block, BlockItem, PARTIALS_MAX_ROUNDS};

    fn item(block: usize, row: usize) -> BlockItem {
        BlockItem {
            q: [32 * row, 0],
            k: [256 * block, 0],
            v: [256 * block, 0],
            c0: 256 * block,
            o: 32 * row,
            row: 32 * row,
            block: None,
        }
    }

    /// Items in burn-tt's order (rows outer, blocks inner): each job one block's, at most `rounds`,
    /// every item once, in order within a block.
    #[test]
    fn a_job_is_one_blocks_rows() {
        let items: Vec<BlockItem> = (0..20)
            .flat_map(|r| (0..3).map(move |b| item(b, r)))
            .collect();
        for rounds in [1, 3, 8, 64] {
            let groups = rounds_of_a_block(&items, rounds);
            let mut seen: Vec<(usize, usize)> =
                groups.iter().flatten().map(|i| (i.o, i.c0)).collect();
            assert_eq!(seen.len(), items.len(), "rounds {rounds}: items in jobs");
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(
                seen.len(),
                items.len(),
                "rounds {rounds}: an item lost or twice"
            );
            for g in &groups {
                assert!(g.len() <= rounds, "rounds {rounds}: a job of {}", g.len());
                assert!(
                    g.iter().all(|i| i.k == g[0].k && i.c0 == g[0].c0),
                    "rounds {rounds}: mixed blocks"
                );
                assert!(
                    g.windows(2).all(|w| w[0].o < w[1].o),
                    "rounds {rounds}: out of order"
                );
            }
            assert_eq!(
                groups.len(),
                3 * 20usize.div_ceil(rounds),
                "rounds {rounds}"
            );
        }
        // A chosen block is its own key: the same `k` with another register is another block.
        let mut a = item(0, 0);
        a.block = Some(1);
        let b = item(0, 1);
        assert_eq!(rounds_of_a_block(&[a, b], 8).len(), 2);
    }

    #[test]
    fn rounds_leave_each_unit_four_jobs() {
        assert_eq!(partials_rounds(18_432, 120), PARTIALS_MAX_ROUNDS);
        assert_eq!(partials_rounds(64, 2), 8);
        assert_eq!(partials_rounds(40, 2), 5);
        assert_eq!(partials_rounds(3, 8), 1);
    }
}
