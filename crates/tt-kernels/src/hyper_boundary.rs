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

/// What a boundary writes: the streams after the write (`x' = x + cat_s(y w_s)`) and their norm
/// (`xn`, not written where the boundary goes on to the read's mix: it stays in L1); with a
/// [`Mix`], `xn @ down` (`[rows, R]`) and `xn @ inject` (`[rows, S]`); with its `up`, the read
/// itself in their place: `mixed` (`[rows, H]`, the streams' mean of `sigmoid(up(silu(low / S)))
/// xn`) and `weights` (`[rows, S]`, `2 sigmoid(injected / S)`), and `gated` its scratch.
pub struct Written {
    pub x: DramTensor,
    pub xn: Option<DramTensor>,
    pub low: Option<DramTensor>,
    pub injected: Option<DramTensor>,
    pub gated: Option<DramTensor>,
    pub mixed: Option<DramTensor>,
    pub weights: Option<DramTensor>,
}

impl Written {
    /// `xn`'s shape and layout, where its tiles would be: what a product names as its `A`, whose
    /// tiles it copies from L1 instead.
    pub fn norm_shape(&self) -> &DramTensor {
        self.xn.as_ref().unwrap_or(&self.x)
    }

    /// Every tensor it holds.
    pub fn tensors(&self) -> impl Iterator<Item = &DramTensor> {
        [
            Some(&self.x),
            self.xn.as_ref(),
            self.low.as_ref(),
            self.injected.as_ref(),
            self.gated.as_ref(),
            self.mixed.as_ref(),
            self.weights.as_ref(),
        ]
        .into_iter()
        .flatten()
    }
}

/// The read's products over `xn`, each member's `A` read from its group's L1 (`op::READ_L1`):
/// `down` (`[S H, R]`) and `inject` (`[S H, S]`), stored weights in any edge format, with the
/// route and fidelity the session's product resolves for them and the `K` chunk its block takes
/// (`Session::product_block`): each output tile's `K` chain is then the product's, in chunks of
/// `k_chunk` tiles reloaded from FP32 partials, so its bits are the product's.
pub struct Mix<'a> {
    pub down: &'a DramTensor,
    pub inject: Option<&'a DramTensor>,
    /// `up` (`[R, S H]`) and the `K` chunk of its product over `low`'s shape: the boundary then
    /// computes the read whole.
    pub up: Option<(&'a DramTensor, usize)>,
    pub route: crate::matmul::SrcRoute,
    pub fidelity: crate::matmul::Fidelity,
    pub k_chunk: usize,
    /// The session's math mode: each element-wise kind is the one the separate op would run.
    pub math: crate::sfpu::approx::MathMode,
}

/// What a caller asks of a boundary's products: the session resolves the rest ([`Mix`]).
pub struct MixAsk<'a> {
    pub down: &'a DramTensor,
    pub inject: Option<&'a DramTensor>,
    pub up: Option<&'a DramTensor>,
    pub route: crate::matmul::SrcRoute,
    pub fidelity: crate::matmul::Fidelity,
}

impl Mix<'_> {
    fn check(&self, width: usize) -> Result<()> {
        if let Some((up, _)) = self.up {
            if up.rows != self.down.cols || up.cols != width {
                return Err(TensorError::Shape(format!(
                    "a hyper boundary's up of [{}, {}] after a down of {} columns over {width}",
                    up.rows, up.cols, self.down.cols
                )));
            }
        }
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

static WITHHELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control: each group's first member never credits the next with stream 0's
/// statistic, so the next waits on a credit that never comes and the op must fail by its deadline,
/// by name, not hang. Read as a wave is built.
#[doc(hidden)]
pub fn probe_withhold_credit(on: bool) {
    WITHHELD.store(on, std::sync::atomic::Ordering::Relaxed);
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
    scalar_code(kind, [0.0, 0.0], bcast, rows)
}

/// [`eltwise_code`] with the op's scalars.
fn scalar_code(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    rows: usize,
) -> Result<(sk::Operands, crate::code::Code)> {
    code_for_rows_as(kind, scalars, bcast, eltwise_rows(kind, rows), false)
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
        b_at: (code.0 != sk::Operands::Unary).then_some(b),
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
                let withheld =
                    WITHHELD.load(std::sync::atomic::Ordering::Relaxed) && pos == 0 && s == 0;
                let hand: Vec<[u32; 8]> = match next {
                    Some(_) if withheld => Vec::new(),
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
                    match &out.xn {
                        Some(xn) => write_run(xn, r * xct + s * tps + blk.start, n, x).to_vec(),
                        None => Vec::new(),
                    },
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
pub fn outputs(alloc: &mut DramAlloc, b: &Boundary, keep_xn: bool) -> Result<Written> {
    let x = DramTensor::alloc_elem(alloc, b.x.rows, b.x.cols, Elem::F32)?;
    let xn = match keep_xn
        .then(|| DramTensor::alloc_elem(alloc, b.x.rows, b.x.cols, Elem::F32))
        .transpose()
    {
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
        gated: None,
        mixed: None,
        weights: None,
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
    if mix.up.is_some() {
        out.gated = Some(DramTensor::alloc_elem(
            alloc,
            b.x.rows,
            b.x.cols,
            Elem::F32,
        )?);
        out.mixed = Some(DramTensor::alloc_elem(
            alloc,
            b.x.rows,
            b.y.cols,
            Elem::F32,
        )?);
        if let Some(inject) = mix.inject {
            out.weights = Some(DramTensor::alloc_elem(
                alloc,
                b.x.rows,
                inject.cols,
                Elem::F32,
            )?);
        }
    }
    Ok(())
}

/// Whether a group of `k` holds the read's `low` row (`low_cols` columns) where the write's `y`
/// was: the mix's slot for it.
pub fn holds_low(b: &Boundary, k: usize, low_cols: usize) -> bool {
    b.shape()
        .is_ok_and(|(_, tps)| k > 0 && low_cols.div_ceil(32) <= blocks(tps, k)[0].len())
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
        let xn = out.norm_shape().rows_view(r * 32, here)?;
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
        // `K` tile `g` of `xn`'s row: stream `g / tps`'s column tile `j`, in its holder's block.
        let locate = |g: usize| -> Result<(usize, u64)> {
            let (s, j) = (g / tps, g % tps);
            let h = bl
                .iter()
                .position(|b| b.contains(&j))
                .ok_or_else(|| TensorError::Shape(format!("no member holds column tile {j}")))?;
            Ok((h, at.x + (s * nb + j - bl[h].start) as u64 * TILE_SLOT))
        };
        for (c, mut job) in down.into_iter().enumerate() {
            copy_a(&mut job, x0, &holders, (c + 1) % p.k, &locate)?;
            jobs[group[c]].extend(job);
        }
        if let (Some(inject), Some(into)) = (mix.inject, out.injected.as_ref()) {
            let c = p.k - 1;
            let w = inject.cols.div_ceil(32);
            for mut job in product(inject, &into.rows_view(r * 32, here)?, 1, w)? {
                copy_a(&mut job, x0, &holders, (c + 1) % p.k, &locate)?;
                jobs[group[c]].extend(job);
            }
        }
    }
    Ok(jobs)
}

/// Each gather of `A` in `job` (one tile row, whose first tile is `x0`) made a copy from L1:
/// `locate` says which of `holders` holds the row's `K` tile `g`, and where. Runs of consecutive
/// tiles of one holder are one read of at most 16 KiB, from holder `start` on (the probes: a
/// staggered order gains 3-11% over every reader starting at the same holder).
fn copy_a(
    job: &mut Job,
    x0: u32,
    holders: &[(u8, u8)],
    start: usize,
    locate: &dyn Fn(usize) -> Result<(usize, u64)>,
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
                let (h, from) = locate(kk0 + kk)?;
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
                .position(|run| run.0 == start % holders.len())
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

/// The read's element-wise kernels, each the kind the separate op runs in the session's math
/// mode, over `rows` rows.
struct Read {
    div: (sk::Operands, crate::code::Code),
    silu: (sk::Operands, crate::code::Code),
    sigmoid: (sk::Operands, crate::code::Code),
    mul: (sk::Operands, crate::code::Code),
    add: (sk::Operands, crate::code::Code),
    twice: (sk::Operands, crate::code::Code),
}

impl Read {
    fn new(streams: usize, rows: usize, math: crate::sfpu::approx::MathMode) -> Result<Self> {
        let code = |kind: u32, scalar: f32| {
            let op = crate::tensor::Eltwise {
                kind,
                scalar,
                scalar2: 0.0,
            }
            .in_mode(math);
            scalar_code(op.kind, [op.scalar, op.scalar2], Broadcast::None, rows)
        };
        Ok(Read {
            div: code(kind_sfpu::DIV_SCALAR, streams as f32)?,
            silu: code(kind_sfpu::SILU, 0.0)?,
            sigmoid: code(kind_sfpu::SIGMOID, 0.0)?,
            mul: code(crate::kind::MUL, 0.0)?,
            add: code(crate::kind::ADD, 0.0)?,
            twice: code(crate::kind::MUL_SCALAR, 2.0)?,
        })
    }
}

/// `k` after `job`, each kernel between a gather list of its own and a scatter list of its own
/// (a list after a kernel is its scatter, never also the next kernel's gather): empty lists
/// where the job has none.
fn then_kernel(job: &mut Job, k: Step) {
    let n = job.len();
    let is_kernel = |i: usize| matches!(job.get(i), Some(Step::Kernel { .. }));
    let lists = match (
        n,
        n.checked_sub(1).map(is_kernel),
        n.checked_sub(2).map(is_kernel),
    ) {
        (0, ..) => 1,
        (_, Some(true), _) => 2,
        (_, Some(false), Some(true)) => 1,
        _ => 0,
    };
    for _ in 0..lists {
        job.push(list("hyper", Vec::new()));
    }
    job.push(k);
}

/// Wave `wave`'s `up` products, after the products ([`product_jobs`]): each member reads its tile
/// row of `low` where the write's `y` was, takes `silu(low / S)` in place (`DIV_SCALAR`, then
/// `SILU`: Burn's `silu(x) = x sigmoid(x)` bit for bit), and computes `up`'s columns of its own
/// blocks of every stream into `gated`, a product a stream: the session's product (route,
/// fidelity, `K` chunk) with its `A` copied from its own L1.
pub fn up_jobs(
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
    below(at.base, || group_up(b, mix, out, p, tiles, wave, &bl, &at))
}

#[allow(clippy::too_many_arguments)]
fn group_up(
    b: &Boundary,
    mix: &Mix,
    out: &Written,
    p: &Placement,
    tiles: &[(u8, u8)],
    wave: usize,
    bl: &[std::ops::Range<usize>],
    at: &Slots,
) -> Result<Vec<Job>> {
    let refuse = |what: &str| TensorError::Shape(format!("a hyper boundary's read: no {what}"));
    let (up, up_chunk) = mix.up.ok_or_else(|| refuse("up"))?;
    let low = out.low.as_ref().ok_or_else(|| refuse("low"))?;
    let gated = out.gated.as_ref().ok_or_else(|| refuse("scratch"))?;
    let (streams, tps) = b.shape()?;
    let (rows, nb) = (b.x.rows, bl[0].len());
    let (rt, lt) = (rows.div_ceil(32), low.grid()[1]);
    if lt > nb {
        return Err(TensorError::Shape(format!(
            "a hyper boundary's low row of {lt} tiles in a slot of {nb}"
        )));
    }
    let read = Read::new(streams, rows, mix.math)?;
    let rf = MixRoute {
        route: mix.route,
        fidelity: mix.fidelity,
    };
    let mut jobs: Vec<Job> = vec![Vec::new(); tiles.len()];
    // The widest up product that fits ([`widest`]): found once, at the first member's block.
    let fitted = std::cell::Cell::new(None);
    for (g, group) in p.groups.iter().enumerate() {
        let r = wave * p.groups.len() + g;
        if r >= p.rows.min(rt) {
            continue;
        }
        let here = (rows - r * 32).min(32);
        let a = low.rows_view(r * 32, here)?;
        let x0 = a.tensor_ref().first;
        let into = gated.rows_view(r * 32, here)?;
        for (c, &u) in group.iter().enumerate() {
            let blk = bl[c].clone();
            let n = blk.len();
            let job = &mut jobs[u];
            job.push(list("hyper low", read_run(low, r * lt, lt, at.y).to_vec()));
            then_kernel(job, eltwise_kernel(&read.div, lt, at.y, 0, false, at.y)?);
            then_kernel(job, eltwise_kernel(&read.silu, lt, at.y, 0, false, at.y)?);
            job.push(list("hyper", Vec::new()));
            let own = [tiles[u]];
            let locate =
                |g: usize| -> Result<(usize, u64)> { Ok((0, at.y + g as u64 * TILE_SLOT)) };
            let product = |col: usize, n: usize| {
                let dest = into.cols_view(col * 32, n * 32)?.tensor_ref();
                up_product(a.tensor_ref(), here, up, up_chunk, &rf, col, n, dest)
            };
            // At the model's width the block's 22 columns did not fit (run `1797950419`):
            // [`up_width`], found once.
            let width = match fitted.get() {
                Some(w) => w,
                None => {
                    let dest = into.tensor_ref();
                    let w = up_width(a.tensor_ref(), here, up, up_chunk, &rf, n, dest)?
                        .ok_or_else(|| {
                            TensorError::Shape(format!(
                                "a hyper boundary's up: not one of {n} columns fits L1 below \
                                 the boundary's blocks"
                            ))
                        })?;
                    fitted.set(Some(w));
                    w
                }
            };
            for s in 0..streams {
                let mut done = 0;
                while done < n {
                    let w = width.min(n - done);
                    for mut part in product(s * tps + blk.start + done, w)? {
                        copy_a(&mut part, x0, &own, 0, &locate)?;
                        job.extend(part);
                    }
                    done += w;
                }
            }
        }
    }
    Ok(jobs)
}

/// `up`'s product over `n` of its columns from `col` for one tile row `a` (`here` rows of
/// `low`), into `dest`.
#[allow(clippy::too_many_arguments)]
fn up_product(
    a: record::TensorRef,
    here: usize,
    up: &DramTensor,
    up_chunk: usize,
    mix: &MixRoute,
    col: usize,
    n: usize,
    dest: record::TensorRef,
) -> Result<Vec<Job>> {
    use crate::tile_op::{self, matmul::Schedule};
    let mut w = up.tensor_ref();
    // `up`'s columns `col..col + n`: its tile `(kk, j)` is `first + kk ct + j` in either layout
    // (interleaved or by column), so the product over `n` columns from there.
    w.first += col as u32;
    let mut op = tile_op::matmul(
        tile_op::matmul::Side {
            at: a,
            transposed: false,
            elem: Elem::F32,
            live_rows: false,
        },
        tile_op::matmul::Side {
            at: w,
            transposed: false,
            elem: up.elem,
            live_rows: false,
        },
        [here, up.rows, n * 32],
        mix.route,
        mix.fidelity,
        false,
        None,
        Schedule::BlockStream {
            tiles: [1, up_chunk, n],
        },
        crate::matmul::Out::Fp32,
    )?;
    if let Some(first) = op.results.first_mut() {
        first.layout = tile_op::Layout::Tiles(dest);
    }
    op.jobs_described(1, crate::tensor::Overlap::Off, 0)
        .map(|(parts, _)| parts)
}

/// A product's route and fidelity.
pub(crate) struct MixRoute {
    pub route: crate::matmul::SrcRoute,
    pub fidelity: crate::matmul::Fidelity,
}

/// The widest of a member's `n` columns up's product lowers in the arena as it stands (below the
/// boundary's blocks, [`below`]): `n`, else `n` in 2, 3, ... even pieces, the first whose width
/// fits; `None` where not one column fits. Its output sets are two of `width` FP32 tiles, so the
/// width is what L1 bounds; each output tile's `K` chain is the same at any width, so the bits
/// are too. A refusal other than L1's room is returned as it is.
fn up_width(
    a: record::TensorRef,
    here: usize,
    up: &DramTensor,
    up_chunk: usize,
    mix: &MixRoute,
    n: usize,
    dest: record::TensorRef,
) -> Result<Option<usize>> {
    let cap = match UP_WIDTH.load(std::sync::atomic::Ordering::Relaxed) {
        0 => n,
        c => c,
    };
    let mut last = None;
    for pieces in 1..=n {
        let w = n.div_ceil(pieces);
        if Some(w) == last || w > cap {
            continue;
        }
        last = Some(w);
        match up_product(a, here, up, up_chunk, mix, 0, w, dest) {
            Ok(_) => return Ok(Some(w)),
            Err(TensorError::Shape(e)) if e.contains("does not fit the") => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

static UP_WIDTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A gate's: up's products at most `cap` columns wide (`0`: as wide as fit, [`up_width`]), so
/// that a small shape splits its members' blocks as the model's does. Read as a wave's up is
/// built.
#[doc(hidden)]
pub fn probe_up_width(cap: usize) {
    UP_WIDTH.store(cap, std::sync::atomic::Ordering::Relaxed);
}

/// [`up_width`] for a boundary in groups of `k` (its first member's block, the widest) over
/// `low` (`[rows, R]`): what the session checks before it takes the boundary
/// (`Session::hyper_boundary_refusal`).
pub fn up_fits(
    b: &Boundary,
    k: usize,
    low: &DramTensor,
    up: &DramTensor,
    up_chunk: usize,
    route: crate::matmul::SrcRoute,
    fidelity: crate::matmul::Fidelity,
) -> Result<Option<usize>> {
    let (streams, tps) = b.shape()?;
    let n = blocks(tps, k)[0].len();
    let at = slots(streams, n.max(1))?;
    let a = low.rows_view(0, low.rows.min(32))?;
    let mix = MixRoute { route, fidelity };
    below(at.base, || {
        up_width(
            a.tensor_ref(),
            a.rows,
            up,
            up_chunk,
            &mix,
            n,
            low.tensor_ref(),
        )
    })
}

static REVERSED_FOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control: the read sums the streams last first, so its mean rounds in
/// another order and must differ. Read as a wave's read is built.
#[doc(hidden)]
pub fn probe_reverse_fold(on: bool) {
    REVERSED_FOLD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Wave `wave`'s read, after the `up` products ([`up_jobs`]): each member gates each stream's
/// block, `sigmoid(m) xn` with `xn` still in its slots, sums the streams in their order and
/// divides by `S` (the composition's fold of narrow slices), writing its block of `mixed`; the
/// last member also takes `2 sigmoid(injected / S)` into `weights`.
pub fn mix_jobs(
    b: &Boundary,
    mix: &Mix,
    out: &Written,
    p: &Placement,
    tiles: &[(u8, u8)],
    wave: usize,
) -> Result<Vec<Job>> {
    let (streams, tps) = b.shape()?;
    let bl = blocks(tps, p.k);
    let at = slots(streams, bl[0].len().max(1))?;
    below(at.base, || {
        let refuse = |what: &str| TensorError::Shape(format!("a hyper boundary's read: no {what}"));
        let gated = out.gated.as_ref().ok_or_else(|| refuse("scratch"))?;
        let mixed = out.mixed.as_ref().ok_or_else(|| refuse("mixed"))?;
        let (rows, nb) = (b.x.rows, bl[0].len());
        let rt = rows.div_ceil(32);
        let (xct, hct) = (b.x.grid()[1], mixed.grid()[1]);
        let read = Read::new(streams, rows, mix.math)?;
        let slot = |base: u64, i: usize| base + i as u64 * TILE_SLOT;
        let mut jobs: Vec<Job> = vec![Vec::new(); tiles.len()];
        for (g, group) in p.groups.iter().enumerate() {
            let r = wave * p.groups.len() + g;
            if r >= p.rows.min(rt) {
                continue;
            }
            for (c, &u) in group.iter().enumerate() {
                let blk = bl[c].clone();
                let n = blk.len();
                let job = &mut jobs[u];
                for s in 0..streams {
                    let x = slot(at.x, s * nb);
                    job.push(list(
                        "hyper gated",
                        read_run(gated, r * xct + s * tps + blk.start, n, at.y).to_vec(),
                    ));
                    then_kernel(job, eltwise_kernel(&read.sigmoid, n, at.y, 0, false, at.y)?);
                    then_kernel(job, eltwise_kernel(&read.mul, n, at.y, x, false, x)?);
                    job.push(list("hyper", Vec::new()));
                }
                // The streams summed in their order; reversed only by a gate's negative control.
                let order: Vec<usize> =
                    match REVERSED_FOLD.load(std::sync::atomic::Ordering::Relaxed) {
                        true => (0..streams).rev().collect(),
                        false => (0..streams).collect(),
                    };
                let first = slot(at.x, order[0] * nb);
                for &s in &order[1..] {
                    then_kernel(
                        job,
                        eltwise_kernel(&read.add, n, first, slot(at.x, s * nb), false, first)?,
                    );
                }
                then_kernel(job, eltwise_kernel(&read.div, n, first, 0, false, first)?);
                job.push(list(
                    "hyper mixed",
                    write_run(mixed, r * hct + blk.start, n, first).to_vec(),
                ));
                if let (true, Some(injected), Some(weights)) =
                    (c + 1 == p.k, out.injected.as_ref(), out.weights.as_ref())
                {
                    let ict = injected.grid()[1];
                    job.push(list(
                        "hyper injected",
                        read_run(injected, r * ict, ict, at.inj).to_vec(),
                    ));
                    for code in [&read.div, &read.sigmoid, &read.twice] {
                        then_kernel(job, eltwise_kernel(code, ict, at.inj, 0, false, at.inj)?);
                    }
                    job.push(list(
                        "hyper weights",
                        write_run(weights, r * ict, ict, at.inj).to_vec(),
                    ));
                }
            }
        }
        Ok(jobs)
    })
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
