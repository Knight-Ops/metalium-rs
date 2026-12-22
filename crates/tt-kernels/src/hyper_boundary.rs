//! A hyper-connection boundary (a block's write `x' = x + cat_s(y w_s)`, then the next block's
//! read of `x'`: the streams' grouped norm, `down`, `up`, the gated mean and `inject`) as one
//! launch a unit: L1 dataflow plan, Phase 4.0 (`docs/learnings/performance-log.md`, the L1
//! region probes of 2026-12-22).
//!
//! A unit owns one tile row and one column block of every stream, so the write, the gating and
//! the streams' mean stay on the unit; only the norm's statistic (handed down a group, unit to
//! unit) and the products' contraction over all `S H` columns (read from the group's other units'
//! L1) cross units. A group is `k` units of one grid column: the probes measured four units each
//! reading the other three's 256 KiB in 34.1 us down a column against 58.5 us along a row (a
//! row's reads share NoC 0's links), in 16 KiB reads (4 KiB ones 2.7x slower), each unit reading
//! its holders in a staggered order.
//!
//! This module places the boundary: its groups come from the session's units, which are the
//! chip's discovered grid (ARC; harvesting differs between chips), never a fixed one. A column
//! with fewer than `k` units gives no group from what is left, and with no group at all the
//! boundary is not placed (the caller composes it).

/// Most units in a group: a group's units hand the statistic on one at a time.
pub const MAX_K: usize = 8;

/// The largest peer read (`tt_isa::dm::MAX_REQUEST_BYTES`): a reader's rate falls ~4x at 4 KiB.
pub const PEER_READ: u32 = 16 * 1024;

/// Where a boundary runs: its groups of units and the tile row each group takes in each wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// Units a group.
    pub k: usize,
    /// Each group's units (indices into the session's units), top to bottom of one grid column.
    pub groups: Vec<Vec<usize>>,
    /// Each tile row's group: row `r` on group `r % groups`, wave `r / groups`.
    pub rows: usize,
}

impl Placement {
    /// The group tile row `r` runs on.
    pub fn group_of(&self, r: usize) -> usize {
        r % self.groups.len()
    }

    /// The tile rows of group `g`, in the order it runs them.
    pub fn rows_of(&self, g: usize) -> impl Iterator<Item = usize> + '_ {
        (g..self.rows).step_by(self.groups.len())
    }

    /// Waves: the most tile rows any group runs.
    pub fn waves(&self) -> usize {
        self.rows.div_ceil(self.groups.len())
    }

    /// Units that run nothing: neither in a group, nor in a group with a row.
    pub fn idle(&self, units: usize) -> usize {
        let busy = self.groups.len().min(self.rows) * self.k;
        units - busy
    }
}

/// Groups of `k` units down each grid column of `tiles` (the session's units' `(x, y)`, in unit
/// order): each column's units top to bottom, cut into runs of `k` from the top; what is left of
/// a column below its last whole run joins no group. Ordered by column, then down it.
pub fn column_groups(tiles: &[(u8, u8)], k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return Vec::new();
    }
    let mut columns: std::collections::BTreeMap<u8, Vec<(u8, usize)>> = Default::default();
    for (i, &(x, y)) in tiles.iter().enumerate() {
        columns.entry(x).or_default().push((y, i));
    }
    let mut groups = Vec::new();
    for units in columns.values_mut() {
        units.sort_unstable();
        for run in units.chunks_exact(k) {
            groups.push(run.iter().map(|&(_, i)| i).collect());
        }
    }
    groups
}

/// The boundary of `rows` tile rows over `tiles` (the session's units' `(x, y)`) in groups of
/// `k`, or `None` where no grid column has `k` units (or `k` is outside `2..=MAX_K`).
pub fn place(tiles: &[(u8, u8)], k: usize, rows: usize) -> Option<Placement> {
    if !(2..=MAX_K).contains(&k) || rows == 0 {
        return None;
    }
    let groups = column_groups(tiles, k);
    (!groups.is_empty()).then_some(Placement { k, groups, rows })
}

/// A stream's `tiles` column tiles in `k` blocks, the larger first (`[13, 13, 13, 13, 12]` for 64
/// in 5): member `c` of a group owns block `c` of every stream.
pub fn blocks(tiles: usize, k: usize) -> Vec<std::ops::Range<usize>> {
    let (q, r) = (tiles / k, tiles % k);
    let mut at = 0;
    (0..k)
        .map(|c| {
            let n = q + usize::from(c < r);
            at += n;
            at - n..at
        })
        .collect()
}

/// The order member `c` of a group of `k` reads its holders: `c + 1`, `c + 2`, ... around the
/// group, so no holder starts with every reader (the probes: 3-11% over one order for all).
pub fn holders(c: usize, k: usize) -> impl Iterator<Item = usize> {
    (1..k).map(move |i| (c + i) % k)
}

// ---------------------------------------------------------------------------------------------
// The jobs.

use std::sync::Arc;

use tt_isa::dm::{credit_word, op, record, TILE_DATA, TILE_SLOT};

use crate::sfpu::kernel::{self as sk, Formats, A_ROW, OUT_ROW};
use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
use crate::sfpu::{norm, reduce, Format, LReg, Program};
use crate::tensor::{
    eltwise_rows, share_semaphore_init, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError,
};

/// The op-level credit word in which a member counts the accumulators handed to it, one a stream.
pub const CARRIED: u32 = 0;
/// The op-level credit word in which a member counts the statistics its group's last member
/// returns to it, one a stream.
pub const RETURNED: u32 = 1;

/// A boundary's inputs: the streams `x` (`[rows, S H]`), the block's output `y` (`[rows, H]`),
/// its weights `w` (`[rows, S]`), and the norm's scale `1 + g` (`[1, S H]`), all F32.
pub struct Boundary<'a> {
    pub x: &'a DramTensor,
    pub y: &'a DramTensor,
    pub w: &'a DramTensor,
    pub scale: &'a DramTensor,
    pub eps: f32,
}

/// What a boundary writes: the streams after the write (`x' = x + cat_s(y w_s)`) and their norm;
/// with a [`Mix`], `xn @ down` (`[rows, R]`) and `xn @ inject` (`[rows, S]`).
pub struct Written {
    pub x: DramTensor,
    pub xn: DramTensor,
    pub low: Option<DramTensor>,
    pub injected: Option<DramTensor>,
}

/// The read's products over `xn`, each member's `A` read from its group's L1 (`op::READ_L1`):
/// `down` (`[S H, R]`) and `inject` (`[S H, S]`), stored weights in any edge format, with the
/// route and fidelity the session's product resolves for them and the `K` chunk its block takes
/// (`Session::product_block`): each output tile's `K` chain is then the product's, in chunks of
/// `k_chunk` tiles reloaded from FP32 partials, so its bits are the product's.
pub struct Mix<'a> {
    pub down: &'a DramTensor,
    pub inject: Option<&'a DramTensor>,
    pub route: crate::matmul::SrcRoute,
    pub fidelity: crate::matmul::Fidelity,
    pub k_chunk: usize,
}

/// What a caller asks of a boundary's products: the session resolves the rest ([`Mix`]).
pub struct MixAsk<'a> {
    pub down: &'a DramTensor,
    pub inject: Option<&'a DramTensor>,
    pub route: crate::matmul::SrcRoute,
    pub fidelity: crate::matmul::Fidelity,
}

impl Mix<'_> {
    fn check(&self, width: usize) -> Result<()> {
        for t in std::iter::once(self.down).chain(self.inject) {
            if t.rows != width {
                return Err(TensorError::Shape(format!(
                    "a hyper boundary's product of [{}, {}] over {width} columns",
                    t.rows, t.cols
                )));
            }
        }
        if self.k_chunk == 0 {
            return Err(TensorError::Shape("a hyper boundary's K chunk of 0".into()));
        }
        Ok(())
    }
}

impl Boundary<'_> {
    /// Streams, and a stream's column tiles; or why the op does not take these inputs.
    pub fn shape(&self) -> Result<(usize, usize)> {
        let refuse = |why: String| Err(TensorError::Shape(format!("a hyper boundary: {why}")));
        for (t, what) in [
            (self.x, "x"),
            (self.y, "y"),
            (self.w, "w"),
            (self.scale, "scale"),
        ] {
            t.expect(what, Elem::F32)?;
        }
        let (rows, s) = (self.x.rows, self.w.cols);
        if self.y.rows != rows || self.w.rows != rows {
            return refuse(format!(
                "rows x {rows}, y {}, w {}",
                self.y.rows, self.w.rows
            ));
        }
        if s == 0 || s > 32 || self.x.cols != s * self.y.cols || self.y.cols % 32 != 0 {
            return refuse(format!(
                "x of {} columns, {s} streams of y's {}",
                self.x.cols, self.y.cols
            ));
        }
        if (self.scale.rows, self.scale.cols) != (1, self.x.cols) {
            return refuse(format!(
                "a scale of [{}, {}] for {} columns",
                self.scale.rows, self.scale.cols, self.x.cols
            ));
        }
        let tps = self.y.cols / 32;
        if !norm::fits(self.y.cols) {
            return refuse(format!("a stream of {} columns", self.y.cols));
        }
        Ok((s, tps))
    }
}

static REVERSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control: the statistic visits a group's blocks in reverse order, so its
/// sums run in another order and the norm must differ. Read as a wave is built.
#[doc(hidden)]
pub fn probe_reverse_chain(on: bool) {
    REVERSED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `Dst`'s accumulator handed in: the carried tile, unpacked to `A_ROW`, copied as it is.
fn carry_in() -> Vec<tt_isa::isa::Instruction> {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        p.store(LReg::L0, Format::Int32, OUT_ROW + o);
    });
    p.finish()
}

/// Where one unit's tiles lie: every unit of a boundary the same. Blocks a phase uses alone share
/// a slot (the write's `y` and the norm's scale; the write's injection and the norm's quotient), so
/// a unit holds `S nb + 2 nb + 4 S + 1` tiles: at the model's width (64 tiles a stream) 149 at
/// `k = 3`, 113 at 4 and 95 at 5, against the arena's ~220 FP32 slots.
struct Slots {
    /// The lowest address the boundary holds: what runs beside it plans below.
    base: u64,
    /// `x`, then `x'`, then `xn` in place: stream `s`'s block at `x + s nb`.
    x: u64,
    /// The write's `y`; in the norm, the stream's block of the scale.
    y: u64,
    w: u64,
    /// Stream `s`'s weight column in column 0.
    wc: u64,
    /// The write's `y w_s`; in the norm, the quotient before it is scaled.
    inj: u64,
    /// Stream `s`'s accumulator handed in.
    carry: u64,
    /// Stream `s`'s accumulator, or on the last member its statistic.
    acc: u64,
    /// Stream `s`'s statistic returned.
    stat: u64,
}

impl Slots {
    fn gamma(&self) -> u64 {
        self.y
    }

    fn applied(&self) -> u64 {
        self.inj
    }
}

/// FP32 tiles a unit holds at `streams` streams of blocks of `nb` tiles.
pub fn unit_tiles(streams: usize, nb: usize) -> usize {
    streams * nb + 2 * nb + 4 * streams + 1
}

fn slots(streams: usize, nb: usize) -> Result<Slots> {
    let mut req = crate::l1::Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    let n = |t: usize| t as u64 * TILE_SLOT;
    let named = [
        ("hyper x", streams * nb),
        ("hyper y or scale", nb),
        ("hyper w", 1),
        ("hyper w columns", streams),
        ("hyper injection or quotient", nb),
        ("hyper carried", streams),
        ("hyper accumulator", streams),
        ("hyper statistic", streams),
    ];
    debug_assert_eq!(
        named.iter().map(|(_, t)| t).sum::<usize>(),
        unit_tiles(streams, nb)
    );
    for (name, t) in named {
        req.scratch(name, n(t), align, 0..1);
    }
    let req = Arc::new(req);
    // At the arena's top: a product lowered below it (`crate::l1::set_arena_end`) plans its
    // staging under what the boundary holds.
    let arena = crate::l1::arena();
    let size = unit_tiles(streams, nb) as u64 * TILE_SLOT;
    let refuse = |why: String| TensorError::Shape(format!("a hyper boundary's L1: {why}"));
    if size > arena.len() {
        return Err(refuse(format!(
            "{size} bytes in an arena of {}",
            arena.len()
        )));
    }
    let top = tt_isa::l1::Region {
        name: "a hyper boundary's blocks",
        base: arena.end - size,
        end: arena.end,
    };
    let plan = req.plan(top).map_err(|e| refuse(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    Ok(Slots {
        base: top.base,
        x: l1.addr("hyper x"),
        y: l1.addr("hyper y or scale"),
        w: l1.addr("hyper w"),
        wc: l1.addr("hyper w columns"),
        inj: l1.addr("hyper injection or quotient"),
        carry: l1.addr("hyper carried"),
        acc: l1.addr("hyper accumulator"),
        stat: l1.addr("hyper statistic"),
    })
}

fn read_run(t: &DramTensor, first: usize, n: usize, at: u64) -> [[u32; 8]; 3] {
    let r = t.tensor_ref().encode();
    [
        [
            record::READ_RUN,
            first as u32,
            n as u32,
            at as u32,
            0,
            t.grid()[1] as u32,
            0,
            0,
        ],
        r[0],
        r[1],
    ]
}

fn write_run(t: &DramTensor, first: usize, n: usize, from: u64) -> [[u32; 8]; 3] {
    let r = t.tensor_ref().encode();
    [
        [
            record::WRITE_RUN,
            first as u32,
            n as u32,
            from as u32,
            0,
            0,
            0,
            0,
        ],
        r[0],
        r[1],
    ]
}

fn kernel(
    roles: [Vec<tt_isa::isa::Instruction>; 3],
    loops: [Vec<crate::code::Loop>; 3],
    init: Vec<crate::runtime::SemaphoreInit>,
) -> Step {
    Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    }
}

fn list(what: &'static str, entries: Vec<[u32; 8]>) -> Step {
    Step::List { what, entries }
}

/// The SFPU program of an element-wise `kind` over `a`'s rows as the separate op runs it
/// (`tensor::sfpu_eltwise`), its operands and code.
fn eltwise_code(
    kind: u32,
    bcast: Broadcast,
    rows: usize,
) -> Result<(sk::Operands, crate::code::Code)> {
    code_for_rows_as(kind, [0.0, 0.0], bcast, eltwise_rows(kind, rows), false)
        .ok_or_else(|| TensorError::Shape(format!("no SFPU program for kind {kind}")))
}

/// An element-wise kernel over `tiles` slots from `a` (and `b`) into `out`.
fn eltwise_kernel(
    code: &(sk::Operands, crate::code::Code),
    tiles: usize,
    a: u64,
    b: u64,
    b_once: bool,
    out: u64,
) -> Result<Step> {
    let planned = sk::plan_layout(tiles, code.0).map_err(|e| TensorError::Shape(e.to_string()))?;
    let layout = sk::Layout {
        tiles,
        a_at: a,
        b_at: Some(b),
        b_once,
        b_per: None,
        c_at: None,
        out_at: out,
        sems: planned.sems,
        init: planned.init,
    };
    let (roles, loops) = sk::roles_code_as(&layout, code.0, &code.1, Formats::FP32);
    Ok(kernel(roles, loops, layout.init))
}

/// Wave `wave`'s jobs, one a session unit (`tiles`, in unit order; empty for a unit with no
/// row this wave): each tile row of the wave on its group, member `c` owning block `c` of every
/// stream. A job is whole chunks (a gather list, a kernel, a scatter list), the same number on
/// every unit, as a linked op's must be (`Session`'s linked groups).
pub fn wave_jobs(
    b: &Boundary,
    out: &Written,
    p: &Placement,
    tiles: &[(u8, u8)],
    wave: usize,
) -> Result<Vec<Job>> {
    let (streams, tps) = b.shape()?;
    let base = slots(streams, blocks(tps, p.k)[0].len().max(1))?.base;
    let at = slots(streams, blocks(tps, p.k)[0].len().max(1))?;
    below(base, || write_and_norm(b, out, p, tiles, wave, &at))
}

/// `f` with the arena ending at `base` on this thread: what it plans (a kernel's slots and
/// semaphores, a product's staging) stays under the boundary's blocks.
fn below<T>(base: u64, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let was = crate::l1::set_arena_end(base);
    let r = f();
    crate::l1::set_arena_end(was);
    r
}

fn write_and_norm(
    b: &Boundary,
    out: &Written,
    p: &Placement,
    tiles: &[(u8, u8)],
    wave: usize,
    at: &Slots,
) -> Result<Vec<Job>> {
    let (streams, tps) = b.shape()?;
    let bl = blocks(tps, p.k);
    let nb = bl[0].len();
    if nb == 0 {
        return Err(TensorError::Shape(format!(
            "a hyper boundary of {tps} tiles a stream in groups of {}",
            p.k
        )));
    }
    let rows = b.x.rows;
    let rt = rows.div_ceil(32);
    let (xct, yct, wct) = (b.x.grid()[1], b.y.grid()[1], b.w.grid()[1]);
    let mul = eltwise_code(crate::kind::MUL, Broadcast::Col, rows)?;
    let add = eltwise_code(crate::kind::ADD, Broadcast::None, rows)?;
    let div = eltwise_code(kind_sfpu::DIV, Broadcast::Col, rows)?;
    let scale = eltwise_code(
        crate::kind::MUL,
        if rows == 1 {
            Broadcast::None
        } else {
            Broadcast::Row
        },
        rows,
    )?;
    let stat = norm::Statistic::Rms { eps: b.eps };
    let slot = |base: u64, i: usize| base + i as u64 * TILE_SLOT;
    let mut jobs: Vec<Job> = vec![Vec::new(); tiles.len()];
    // The members in the order the statistic visits their blocks: column order, as the
    // separate op accumulates; reversed only by a gate's negative control.
    let order: Vec<usize> = match REVERSED.load(std::sync::atomic::Ordering::Relaxed) {
        true => (0..p.k).rev().collect(),
        false => (0..p.k).collect(),
    };
    for (g, group) in p.groups.iter().enumerate() {
        let r = wave * p.groups.len() + g;
        if r >= p.rows.min(rt) {
            continue;
        }
        // The statistic's rows: a ragged last tile row's, as the separate op limits them.
        let valid_rows = if r + 1 == rt && rows % 32 != 0 {
            rows % 32
        } else {
            32
        } as u32;
        let (_, fin) = norm::math_of(tps, 32, stat, valid_rows);
        for (c, &u) in group.iter().enumerate() {
            let blk = bl[c].clone();
            let n = blk.len();
            let pos = order.iter().position(|&o| o == c).expect("a member");
            let last = pos + 1 == p.k;
            let mut job = Vec::new();
            // The write: every read first, then each stream's `y w_s` and `x + y w_s`.
            let mut gather = Vec::new();
            for s in 0..streams {
                gather.extend(read_run(
                    b.x,
                    r * xct + s * tps + blk.start,
                    n,
                    slot(at.x, s * nb),
                ));
            }
            gather.extend(read_run(b.y, r * yct + blk.start, n, at.y));
            gather.extend(read_run(b.w, r * wct, 1, at.w));
            // Stream `s`'s weight to column 0 of its own tile, face rows 0-15 of faces 0 and 2:
            // what the composition's narrow of `w` lays out; the tile's header with it.
            for s in 0..streams {
                gather.push([
                    op::COPY_WORDS,
                    at.w as u32,
                    slot(at.wc, s) as u32,
                    (TILE_DATA / 4) as u32,
                    4,
                    4,
                    0,
                    0,
                ]);
                for face in [0u32, 2] {
                    gather.push([
                        op::COPY_WORDS,
                        (at.w + TILE_DATA) as u32 + 4 * (face * 256 + s as u32),
                        (slot(at.wc, s) + TILE_DATA) as u32 + 4 * face * 256,
                        16,
                        64,
                        64,
                        0,
                        0,
                    ]);
                }
            }
            for s in 0..streams {
                let x = slot(at.x, s * nb);
                job.push(list("hyper gather", std::mem::take(&mut gather)));
                job.push(eltwise_kernel(&mul, n, at.y, slot(at.wc, s), true, at.inj)?);
                job.push(list("hyper", Vec::new()));
                job.push(list("hyper", Vec::new()));
                job.push(eltwise_kernel(&add, n, x, at.inj, false, x)?);
                job.push(list(
                    "hyper write",
                    write_run(&out.x, r * xct + s * tps + blk.start, n, x).to_vec(),
                ));
            }
            // The statistic, handed down the group a stream at a time.
            let next = (!last).then(|| tiles[group[order[pos + 1]]]);
            for s in 0..streams {
                let x = slot(at.x, s * nb);
                let mut inputs = Vec::new();
                if pos > 0 {
                    inputs.push(carry_in());
                }
                for j in 0..n {
                    inputs.push(reduce::accumulate_squares(
                        pos == 0 && j == 0,
                        None,
                        valid_rows,
                    ));
                }
                let planned = reduce::plan_layout(1, inputs.len())
                    .map_err(|e| TensorError::Shape(e.to_string()))?;
                let layout = reduce::Layout {
                    in_at: x,
                    out_at: slot(at.acc, s),
                    ..planned
                };
                let carried = pos > 0;
                let finish: &[tt_isa::isa::Instruction] = if last { &fin } else { &[] };
                let (roles, loops) =
                    reduce::roles_code_at(&layout, &inputs, finish, |_, i| match (carried, i) {
                        (true, 0) => slot(at.carry, s),
                        (true, i) => slot(x, i - 1),
                        (false, i) => slot(x, i),
                    });
                // A member pulls its predecessor's accumulator once credited for it: a session's
                // movers may read each other's arena (operand reuse's copies), never write it.
                let wait = match carried.then(|| tiles[group[order[pos - 1]]]) {
                    Some((px, py)) => vec![
                        [
                            op::WAIT_CREDIT,
                            credit_word(CARRIED),
                            s as u32 + 1,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ],
                        [
                            op::READ_L1,
                            px as u32,
                            py as u32,
                            slot(at.acc, s) as u32,
                            slot(at.carry, s) as u32,
                            TILE_SLOT as u32,
                            0,
                            0,
                        ],
                    ],
                    None => Vec::new(),
                };
                let credit = |(x, y): (u8, u8), word: u32| {
                    [
                        op::CREDIT,
                        x as u32,
                        y as u32,
                        credit_word(word),
                        1,
                        0,
                        0,
                        0,
                    ]
                };
                let hand: Vec<[u32; 8]> = match next {
                    Some(n) => vec![credit(n, CARRIED)],
                    None => order[..pos]
                        .iter()
                        .map(|&m| credit(tiles[group[m]], RETURNED))
                        .collect(),
                };
                job.push(list("hyper statistic wait", wait));
                job.push(kernel(roles, loops, layout.init));
                job.push(list("hyper statistic hand-off", hand));
            }
            // The norm: each stream divided by its statistic, then scaled.
            for s in 0..streams {
                let x = slot(at.x, s * nb);
                let (lx, ly) = tiles[group[order[p.k - 1]]];
                let (stat_at, wait) = if last {
                    (slot(at.acc, s), Vec::new())
                } else {
                    (
                        slot(at.stat, s),
                        vec![
                            [
                                op::WAIT_CREDIT,
                                credit_word(RETURNED),
                                s as u32 + 1,
                                0,
                                0,
                                0,
                                0,
                                0,
                            ],
                            [
                                op::READ_L1,
                                lx as u32,
                                ly as u32,
                                slot(at.acc, s) as u32,
                                slot(at.stat, s) as u32,
                                TILE_SLOT as u32,
                                0,
                                0,
                            ],
                        ],
                    )
                };
                job.push(list("hyper norm wait", wait));
                job.push(eltwise_kernel(&div, n, x, stat_at, true, at.applied())?);
                job.push(list("hyper", Vec::new()));
                // The stream's block of the scale, where the write's `y` was.
                job.push(list(
                    "hyper scale",
                    read_run(b.scale, s * tps + blk.start, n, at.gamma()).to_vec(),
                ));
                job.push(eltwise_kernel(
                    &scale,
                    n,
                    at.applied(),
                    at.gamma(),
                    false,
                    x,
                )?);
                job.push(list(
                    "hyper norm write",
                    write_run(&out.xn, r * xct + s * tps + blk.start, n, x).to_vec(),
                ));
            }
            // Each word back to zero: every credit aimed at it counted first.
            let (ux, uy) = tiles[u];
            let mut restore = Vec::new();
            for (word, total) in [
                (CARRIED, if pos > 0 { streams } else { 0 }),
                (RETURNED, if last { 0 } else { streams }),
            ] {
                if total > 0 {
                    restore.push([
                        op::CREDIT,
                        ux as u32,
                        uy as u32,
                        credit_word(word),
                        (total as u32).wrapping_neg(),
                        0,
                        0,
                        0,
                    ]);
                }
            }
            if let Some(Step::List { entries, .. }) = job.last_mut() {
                entries.extend(restore);
            }
            share_semaphore_init(&mut job);
            jobs[u] = job;
        }
    }
    Ok(jobs)
}

/// Allocate a boundary's outputs.
pub fn outputs(alloc: &mut DramAlloc, b: &Boundary) -> Result<Written> {
    let x = DramTensor::alloc_elem(alloc, b.x.rows, b.x.cols, Elem::F32)?;
    let xn = match DramTensor::alloc_elem(alloc, b.x.rows, b.x.cols, Elem::F32) {
        Ok(t) => t,
        Err(e) => {
            alloc.free(&x.placement);
            return Err(e);
        }
    };
    Ok(Written {
        x,
        xn,
        low: None,
        injected: None,
    })
}

/// Allocate the products' outputs into `out`.
pub fn mix_outputs(
    alloc: &mut DramAlloc,
    b: &Boundary,
    mix: &Mix,
    out: &mut Written,
) -> Result<()> {
    out.low = Some(DramTensor::alloc_elem(
        alloc,
        b.x.rows,
        mix.down.cols,
        Elem::F32,
    )?);
    if let Some(inject) = mix.inject {
        out.injected = Some(DramTensor::alloc_elem(
            alloc,
            b.x.rows,
            inject.cols,
            Elem::F32,
        )?);
    }
    Ok(())
}

static WRONG_CHUNK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A gate's negative control: the members' products take `K` in chunks of `chunk` tiles, not the
/// session's product's (`0`: theirs). Read as a wave's products are built.
#[doc(hidden)]
pub fn probe_k_chunk(chunk: usize) {
    WRONG_CHUNK.store(chunk, std::sync::atomic::Ordering::Relaxed);
}

static SWAPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control: each member's copies of `A` read the next member's block where it
/// should read a member's (the right slots, another holder), so the products must differ.
#[doc(hidden)]
pub fn probe_swap_holders(on: bool) {
    SWAPPED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Wave `wave`'s products, one job a session unit, after its write and norm ([`wave_jobs`]): in
/// each group, the members split `down`'s output columns, and the last member computes `inject`.
/// A member's product is the session's own product of its tile row (`tile_op::matmul`, `K`
/// streamed in [`Mix::k_chunk`] chunks), lowered below the boundary's blocks, with each gather's
/// `A` copied from the group's L1 where the norm left `xn` (`op::READ_L1`, at most 16 KiB a read,
/// each member starting at its own holder) and not read from GDDR (`GATHER_A_RESIDENT`).
pub fn product_jobs(
    b: &Boundary,
    mix: &Mix,
    out: &Written,
    p: &Placement,
    tiles: &[(u8, u8)],
    wave: usize,
) -> Result<Vec<Job>> {
    let (streams, tps) = b.shape()?;
    mix.check(b.x.cols)?;
    let bl = blocks(tps, p.k);
    let at = slots(streams, bl[0].len().max(1))?;
    below(at.base, || {
        member_products(b, mix, out, p, tiles, wave, &bl, &at)
    })
}

#[allow(clippy::too_many_arguments)]
fn member_products(
    b: &Boundary,
    mix: &Mix,
    out: &Written,
    p: &Placement,
    tiles: &[(u8, u8)],
    wave: usize,
    bl: &[std::ops::Range<usize>],
    at: &Slots,
) -> Result<Vec<Job>> {
    use crate::tile_op::{self, matmul::Schedule};
    let low = out
        .low
        .as_ref()
        .ok_or_else(|| TensorError::Shape("a hyper boundary's products: no output".into()))?;
    let (rows, tps, nb) = (b.x.rows, b.y.cols / 32, bl[0].len());
    let rt = rows.div_ceil(32);
    let kq = match WRONG_CHUNK.load(std::sync::atomic::Ordering::Relaxed) {
        0 => mix.k_chunk,
        c => c,
    };
    let mut jobs: Vec<Job> = vec![Vec::new(); tiles.len()];
    for (g, group) in p.groups.iter().enumerate() {
        let r = wave * p.groups.len() + g;
        if r >= p.rows.min(rt) {
            continue;
        }
        let here = (rows - r * 32).min(32);
        let xn = out.xn.rows_view(r * 32, here)?;
        let x0 = xn.tensor_ref().first;
        let holders: Vec<(u8, u8)> = group.iter().map(|&u| tiles[u]).collect();
        // One product of the tile row: its jobs a member each; `inject` the last member's.
        let product = |w: &DramTensor, into: &DramTensor, units: usize, nc: usize| {
            let side = |t: &DramTensor| tile_op::matmul::Side {
                at: t.tensor_ref(),
                transposed: false,
                elem: t.elem,
                live_rows: false,
            };
            let mut op = tile_op::matmul(
                side(&xn),
                side(w),
                [here, xn.cols, w.cols],
                mix.route,
                mix.fidelity,
                false,
                None,
                Schedule::BlockStream { tiles: [1, kq, nc] },
                crate::matmul::Out::Fp32,
            )?;
            if let Some(first) = op.results.first_mut() {
                first.layout = tile_op::Layout::Tiles(into.tensor_ref());
            }
            op.jobs_described(units, crate::tensor::Overlap::Off, 0)
                .map(|(jobs, _)| jobs)
        };
        let nt = mix.down.cols.div_ceil(32);
        let down = product(
            mix.down,
            &low.rows_view(r * 32, here)?,
            p.k,
            nt.div_ceil(p.k),
        )?;
        if down.len() > p.k {
            return Err(TensorError::Shape(format!(
                "a hyper boundary's down: {} jobs for {} members",
                down.len(),
                p.k
            )));
        }
        for (c, mut job) in down.into_iter().enumerate() {
            peer_a(&mut job, x0, &holders, c, bl, tps, nb, at.x)?;
            jobs[group[c]].extend(job);
        }
        if let (Some(inject), Some(into)) = (mix.inject, out.injected.as_ref()) {
            let c = p.k - 1;
            let w = inject.cols.div_ceil(32);
            for mut job in product(inject, &into.rows_view(r * 32, here)?, 1, w)? {
                peer_a(&mut job, x0, &holders, c, bl, tps, nb, at.x)?;
                jobs[group[c]].extend(job);
            }
        }
    }
    Ok(jobs)
}

/// Each gather of `A` in `job` (one tile row of `xn`, whose first tile is `x0`) made a copy from
/// the group's L1: `K` tile `kk` is stream `kk / tps`'s column tile `kk % tps`, held by the member
/// whose block holds it at `x + (s nb + j - block start)` tiles. Runs of consecutive tiles of one
/// holder are one read of at most 16 KiB; member `c` reads a chunk's runs from its next holder on.
#[allow(clippy::too_many_arguments)]
fn peer_a(
    job: &mut Job,
    x0: u32,
    holders: &[(u8, u8)],
    c: usize,
    bl: &[std::ops::Range<usize>],
    tps: usize,
    nb: usize,
    x: u64,
) -> Result<()> {
    let refuse = |why: String| TensorError::Shape(format!("a hyper boundary's products: {why}"));
    let per_read = (PEER_READ / TILE_SLOT as u32).max(1) as usize;
    for step in job.iter_mut() {
        let Step::List { entries, .. } = step else {
            continue;
        };
        let mut at = 0;
        while at < entries.len() {
            let head = entries[at];
            let len = record::len(head[0]).max(1);
            if head[0] != record::GATHER || head[1] & record::GATHER_A_RESIDENT != 0 {
                at += len;
                continue;
            }
            let flags = head[1];
            if flags & 1 != 0
                || record::gather_a_tile_format(flags) != Ok(tt_isa::format::TileFormat::FP32)
            {
                return Err(refuse(
                    "an `A` gather not of untransposed FP32 tiles".into(),
                ));
            }
            if head[4] != 0 || head[5] != 1 {
                return Err(refuse(format!(
                    "an `A` strip of rows {}+{}",
                    head[4], head[5]
                )));
            }
            let a = record::TensorRef::decode([entries[at + 1], entries[at + 2]])
                .map_err(|e| refuse(format!("an `A` reference ({e})")))?;
            let kk0 = a
                .first
                .checked_sub(x0)
                .ok_or_else(|| refuse("an `A` before its row".into()))?
                as usize;
            let kt = record::gather_kt(flags) as usize;
            let a_at = head[2] as u64;
            // Runs: (holder, from, to, tiles).
            let mut runs: Vec<(usize, u64, u64, usize)> = Vec::new();
            for kk in 0..kt {
                let g = kk0 + kk;
                let (s, j) = (g / tps, g % tps);
                let h = bl
                    .iter()
                    .position(|b| b.contains(&j))
                    .ok_or_else(|| refuse(format!("no member holds column tile {j}")))?;
                let from = x + (s * nb + j - bl[h].start) as u64 * TILE_SLOT;
                let to = a_at + kk as u64 * TILE_SLOT;
                match runs.last_mut() {
                    Some(run)
                        if run.0 == h
                            && run.3 < per_read
                            && run.1 + run.3 as u64 * TILE_SLOT == from
                            && run.2 + run.3 as u64 * TILE_SLOT == to =>
                    {
                        run.3 += 1
                    }
                    _ => runs.push((h, from, to, 1)),
                }
            }
            // From the member's next holder on (the probes: 3-11% over one order for all).
            let first = runs
                .iter()
                .position(|run| run.0 == (c + 1) % holders.len())
                .unwrap_or(0);
            runs.rotate_left(first);
            let swapped = SWAPPED.load(std::sync::atomic::Ordering::Relaxed);
            let reads: Vec<[u32; 8]> = runs
                .iter()
                .map(|&(h, from, to, n)| {
                    let (hx, hy) = holders[if swapped { (h + 1) % holders.len() } else { h }];
                    [
                        op::READ_L1,
                        hx as u32,
                        hy as u32,
                        from as u32,
                        to as u32,
                        (n as u64 * TILE_SLOT) as u32,
                        0,
                        0,
                    ]
                })
                .collect();
            entries[at][1] |= record::GATHER_A_RESIDENT;
            let n = reads.len();
            entries.splice(at..at, reads);
            at += n + len;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A p150a's Tensix grid with columns `xs` enabled: rows 2-11 of each, in the session's order
    /// (row by row), as discovery gives it.
    fn grid(xs: &[u8]) -> Vec<(u8, u8)> {
        (2..12u8)
            .flat_map(|y| xs.iter().map(move |&x| (x, y)))
            .collect()
    }

    const CARD_0: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14];

    #[test]
    fn card_0s_grid_in_columns_of_4_and_5() {
        let tiles = grid(&CARD_0);
        let p = place(&tiles, 4, 32).unwrap();
        assert_eq!(p.groups.len(), 24, "two groups of 4 a column of 10");
        assert_eq!(p.idle(tiles.len()), 24);
        assert_eq!(p.waves(), 2);
        let p = place(&tiles, 5, 32).unwrap();
        assert_eq!(p.groups.len(), 24);
        assert_eq!(p.idle(tiles.len()), 0);
        for g in &p.groups {
            let x = tiles[g[0]].0;
            let ys: Vec<u8> = g.iter().map(|&u| tiles[u].1).collect();
            assert!(g.iter().all(|&u| tiles[u].0 == x), "one column: {g:?}");
            assert!(
                ys.windows(2).all(|w| w[1] == w[0] + 1),
                "top to bottom: {ys:?}"
            );
        }
    }

    /// Another chip's harvesting: fewer columns, other `x`; and a session of fewer units than the
    /// grid, whose last row is short. Groups come only from whole runs of a column.
    #[test]
    fn a_smaller_or_ragged_grid_gives_fewer_groups() {
        let tiles = grid(&[1, 2, 3, 5, 6, 7, 10, 11, 12, 13]);
        assert_eq!(place(&tiles, 4, 32).unwrap().groups.len(), 20);
        // 37 units: rows 2-4 whole (12 a row), one unit of row 5.
        let tiles: Vec<_> = grid(&CARD_0).into_iter().take(37).collect();
        assert!(place(&tiles, 4, 32).is_some_and(|p| p.groups.len() == 1));
        assert_eq!(place(&tiles, 5, 32), None);
        let tiles: Vec<_> = grid(&CARD_0).into_iter().take(36).collect();
        assert_eq!(place(&tiles, 4, 32), None, "no column has 4 units");
        assert_eq!(place(&grid(&CARD_0), 1, 32), None);
        assert_eq!(place(&grid(&CARD_0), 4, 0), None);
    }

    #[test]
    fn rows_go_round_the_groups_in_waves() {
        let p = place(&grid(&CARD_0), 4, 32).unwrap();
        let mut seen = [0; 32];
        for g in 0..p.groups.len() {
            for r in p.rows_of(g) {
                assert_eq!(p.group_of(r), g);
                seen[r] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1));
        assert_eq!(p.rows_of(0).count(), 2);
        assert_eq!(p.rows_of(8).count(), 1);
    }

    /// At Qwen4's width (four streams of 64 tiles) a unit's blocks fit the arena at k 3, 4 and 5.
    #[test]
    fn the_models_width_fits_a_unit() {
        for (k, tiles) in [(3, 149), (4, 113), (5, 95)] {
            let nb = blocks(64, k)[0].len();
            assert_eq!(unit_tiles(4, nb), tiles, "k {k}");
            assert!(slots(4, nb).is_ok(), "k {k}: {tiles} FP32 tiles");
        }
        assert!(slots(4, 40).is_err(), "257 tiles: past the arena");
    }

    #[test]
    fn blocks_and_holders() {
        let b = blocks(64, 5);
        assert_eq!(
            b.iter().map(|r| r.len()).collect::<Vec<_>>(),
            [13, 13, 13, 13, 12]
        );
        assert_eq!(b.last().unwrap().end, 64);
        assert_eq!(blocks(64, 4)[2], 32..48);
        for k in 2..=MAX_K {
            for c in 0..k {
                let mut h: Vec<_> = holders(c, k).collect();
                assert_eq!(h[0], (c + 1) % k);
                h.push(c);
                h.sort_unstable();
                assert_eq!(h, (0..k).collect::<Vec<_>>());
            }
        }
    }
}
