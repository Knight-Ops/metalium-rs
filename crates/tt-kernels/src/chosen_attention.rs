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

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
use tt_isa::l1::SLOT_DATA;

use crate::block_cache::{blocks_fit, read_blocks, sizes, tile_step, TILE_VALUES};
use crate::job::{read_face_row, slot, Entry};
use crate::laid::{self, Elementwise, TakesB};
use crate::matmul::{Arithmetic, Fidelity, KernelForm, LiveRows, OutputTile, SrcRoute};
use crate::memo::{Keep, KeptPrograms, Scalar};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce::{self, ReduceOp};
use crate::sfpu::{Scope, SfpuOp};
use crate::tensor::{DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError, Work};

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
    raw: [u32; 2],
    /// The run's keys or values as tiles, `kv_slot` apart.
    tiles: u32,
    /// The row's scores, then its exponentials.
    s: u32,
    mask: u32,
    q: u32,
    max: u32,
    sum: u32,
    /// The result so far, and a run's part of it.
    o: u32,
    x: u32,
    /// The row's ids: 16 index tiles' one row each to two kilobytes.
    ids: u32,
    /// The queries' rows, for this job and the next one of its unit: NC reads one job's while B
    /// reads the next's.
    rows: [u32; 2],
    /// Bytes from the arena's base to the last slot's end.
    bytes: u64,
}

/// Index tiles whose one row each share a window of [`IDS_WINDOW`] bytes: a face row is 64 bytes
/// and the two of a tile row 1,024 apart.
const IDS_A_WINDOW: usize = 16;
const IDS_WINDOW: u32 = 2048;

fn plan_slots([dt, kt, nt]: [usize; 3], ids: usize, kv: Elem, halves: usize) -> Option<Slots> {
    let route = crate::attention::kv_route(kv)?;
    let arena = crate::l1::arena();
    let mut at = arena.base;
    // An address past 32 bits is past the arena's end too: the test below refuses the plan.
    let mut take = |bytes: u64| {
        let here = crate::l1::address(at);
        at += bytes.next_multiple_of(tt_isa::dram::ALIGN);
        here
    };
    let datum = if kv == Elem::BF16 { 2 } else { 4 };
    // One alignment unit more, so that the first datum lies `TILE_DATA` past one, as a slot's.
    let raw_bytes = (nt * dt * TILE_VALUES * datum) as u64 + tt_isa::dram::ALIGN;
    let raw0 = take(raw_bytes).saturating_add(SLOT_DATA);
    let raw1 = if halves == 2 {
        take(raw_bytes).saturating_add(SLOT_DATA)
    } else {
        raw0
    };
    let tiles = take((nt * dt) as u64 * u64::from(route.b_slot()));
    let s = take(kt as u64 * TILE_SLOT);
    let mask = take(nt as u64 * TILE_SLOT);
    let q = take(dt as u64 * TILE_SLOT);
    let max = take(TILE_SLOT);
    let sum = take(TILE_SLOT);
    let o = take(dt as u64 * TILE_SLOT);
    let x = take(dt as u64 * TILE_SLOT);
    let ids =
        take(ids.div_ceil(32).div_ceil(IDS_A_WINDOW) as u64 * u64::from(IDS_WINDOW) + TILE_DATA);
    let rows = [0; 2].map(|_| take(u64::from(IDS_WINDOW) + TILE_DATA));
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

impl HeadOf {
    fn dt(&self) -> usize {
        self.d / 32
    }

    /// Runs of key tiles the row's keys take.
    fn runs(&self) -> usize {
        self.kt.div_ceil(self.nt)
    }

    /// Run `b`'s first key tile, and how many it has.
    fn run(&self, b: usize) -> [usize; 2] {
        [b * self.nt, self.nt.min(self.kt - b * self.nt)]
    }

    /// The half that run `b`'s blocks are read to: every tileize's in turn, the values' after the keys'.
    fn raw(&self, values: bool, b: usize) -> u32 {
        self.at.raw[(b + usize::from(values) * self.runs()) % self.halves]
    }
}

fn build(keep: &Keep, head: &HeadOf) -> Result<Vec<(Part, Step)>> {
    let route = crate::attention::kv_route(head.kv)
        .ok_or_else(|| shape_error(format!("{:?} keys", head.kv)))?;
    crate::l1::note_planned_top(crate::l1::arena().base + head.at.bytes);
    let mut build = Build {
        keep,
        head,
        route,
        out: Vec::new(),
    };
    for b in 0..head.runs() {
        build.score(b)?;
    }
    build.exponentials()?;
    for b in 0..head.runs() {
        build.attend(b)?;
    }
    build.normalize()?;
    Ok(build.out)
}

/// [`build`] as it goes: a head, and its kernels so far.
struct Build<'a> {
    keep: &'a Keep,
    head: &'a HeadOf,
    route: SrcRoute,
    out: Vec<(Part, Step)>,
}

impl Build<'_> {
    /// Run `b`'s scores, scaled and masked: its keys tileized, `q K^T`, the fill.
    fn score(&mut self, b: usize) -> Result<()> {
        let (at, dt, [first, n]) = (&self.head.at, self.head.dt(), self.head.run(b));
        // `K`'s tile `(r, c)` where a product reads `K^T`'s `(c, r)`, the unpacker transposing it.
        let keys = (0..dt).flat_map(|c| (0..n).map(move |r| (r, c)));
        self.tileize(false, b, keys)?;
        let outputs = (0..n)
            .map(|j| OutputTile {
                pairs: (0..dt)
                    .map(|c| (slot(at.q, c), self.tile(c * n + j)))
                    .collect(),
                out: slot(at.s, first + j) + SLOT_DATA,
            })
            .collect();
        let scores = self.product(outputs, [1, dt, n], true)?;
        self.out.push((Part::Score, scores));
        let fill = [self.head.scale.get(), f32::NEG_INFINITY];
        let s = slot(at.s, first);
        let (kind, bcast, rows) = (kind_sfpu::SCALE_MASK_FILL, Broadcast::Row, self.live());
        let masked = self.each(kind, fill, bcast, rows, n, [s, at.mask, s])?;
        self.out.push((Part::Mask { b }, masked));
        Ok(())
    }

    /// The row's scores as exponentials of what each is under the largest, and their sum.
    fn exponentials(&mut self) -> Result<()> {
        let (at, kt) = (&self.head.at, self.head.kt);
        let max = self.over_row(ReduceOp::Max, -f32::MAX, at.max)?;
        let rows = self.live().nonpositive_exponents();
        let (kind, bcast) = (kind_sfpu::SUB_EXP, Broadcast::Col);
        let exp = self.each(kind, [0.0; 2], bcast, rows, kt, [at.s, at.max, at.s])?;
        let sum = self.over_row(ReduceOp::Sum, f32::MIN_POSITIVE, at.sum)?;
        self.out
            .extend([max, exp, sum].map(|step| (Part::Other, step)));
        Ok(())
    }

    /// Run `b`'s part of the result: its values tileized, `P V`, added to the runs' before.
    fn attend(&mut self, b: usize) -> Result<()> {
        let (at, dt, [first, n]) = (&self.head.at, self.head.dt(), self.head.run(b));
        let values = (0..n).flat_map(|r| (0..dt).map(move |c| (r, c)));
        self.tileize(true, b, values)?;
        let to = if b == 0 { at.o } else { at.x };
        let outputs = (0..dt)
            .map(|c| OutputTile {
                pairs: (0..n)
                    .map(|r| (slot(at.s, first + r), self.tile(r * dt + c)))
                    .collect(),
                out: slot(to, c) + SLOT_DATA,
            })
            .collect();
        let part = self.product(outputs, [1, n, dt], false)?;
        self.out.push((Part::Other, part));
        if b > 0 {
            let (kind, bcast, rows) = (crate::kind::ADD, Broadcast::None, self.live());
            let sum = self.each(kind, [0.0; 2], bcast, rows, dt, [at.o, at.x, at.o])?;
            self.out.push((Part::Other, sum));
        }
        Ok(())
    }

    /// The result over the exponentials' sum.
    fn normalize(&mut self) -> Result<()> {
        let (at, dt) = (&self.head.at, self.head.dt());
        let (kind, bcast, rows) = (kind_sfpu::DIV, Broadcast::Col, self.live());
        let out = self.each(kind, [0.0; 2], bcast, rows, dt, [at.o, at.sum, at.o])?;
        self.out.push((Part::Other, out));
        Ok(())
    }

    /// The rows of a tile that hold the head's queries.
    fn live(&self) -> Scope {
        Scope::rows(self.head.per as u32)
    }

    /// Where tile `n` of a run lies.
    fn tile(&self, n: usize) -> u32 {
        self.head.at.tiles + n as u32 * self.route.b_slot()
    }

    /// Run `b`'s blocks as read, to the run's tiles in the order of `tiles`, each a row and a column of
    /// the run's.
    fn tileize(
        &mut self,
        values: bool,
        b: usize,
        tiles: impl Iterator<Item = (usize, usize)>,
    ) -> Result<()> {
        let &HeadOf { d, kv, ref at, .. } = self.head;
        let datum = if kv == Elem::BF16 { 2 } else { 4 };
        let (raw, pitch) = (self.head.raw(values, b), d * datum);
        let from = |(r, c)| raw + (r * 32 * pitch + c * 32 * datum) as u32;
        let blocks: Vec<u32> = tiles.map(from).collect();
        let step = tile_step(&blocks, pitch as u32, at.tiles, kv)?;
        self.out.push((Part::Tile { values, b }, step));
        Ok(())
    }

    fn product(
        &self,
        outputs: Vec<OutputTile>,
        shape: [usize; 3],
        b_transposed: bool,
    ) -> Result<Step> {
        let form = KernelForm {
            b_transposed,
            live: LiveRows::for_rows(self.head.per),
            ..KernelForm::PLAIN
        };
        let how = Arithmetic {
            route: self.route,
            fidelity: self.head.fidelity,
        };
        laid::product(self.keep, &outputs, shape, how, form).map_err(shape_error)
    }

    /// `out = a (kind) b` over `rows` of `n` tiles.
    fn each(
        &self,
        kind: SfpuOp,
        scalars: [f32; 2],
        bcast: Broadcast,
        rows: Scope,
        n: usize,
        [a, b, out]: [u32; 3],
    ) -> Result<Step> {
        let (operands, code) = laid::code_of(kind, scalars, bcast, rows).map_err(shape_error)?;
        let step = Elementwise {
            operands,
            code,
            tiles: n,
            a,
            b: Some(b),
            c: None,
            out,
            takes_b: TakesB::of(bcast),
        };
        step.step(self.keep, None).map_err(shape_error)
    }

    /// The row's scores reduced to one datum a query at `out`, `clamp` at least.
    fn over_row(&self, reduction: ReduceOp, clamp: f32, out: u32) -> Result<Step> {
        let &HeadOf { per, kt, .. } = self.head;
        let layout = reduce::Layout {
            in_at: self.head.at.s,
            out_at: out,
            ..reduce::plan_layout(1, kt).map_err(shape_error)?
        };
        let (inputs, mut fin) = reduce::math_programs_rows(reduction, kt, 32, per as u32);
        let (kind, clamp) = (kind_sfpu::CLAMP_MIN, [clamp, 0.0]);
        fin.extend(
            crate::sfpu::ops::exact_in_place(kind, clamp, sk::OUT_ROW, self.live())
                .ok_or_else(|| shape_error("a reduction's clamp is no exact kind"))?,
        );
        let programs = self
            .keep
            .programs(reduce::roles_code(&layout, &inputs, &fin));
        Ok(Step::kernel(programs, layout.init, None))
    }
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

impl Operands<'_> {
    /// Refused where a tensor is not of `x`'s shape, or a job of it does not fit L1.
    fn check(&self, x: &Shape) -> Result<()> {
        let Operands {
            q,
            k,
            v,
            ids,
            skip,
            rows,
        } = *self;
        q.expect("queries", Elem::F32)?;
        v.expect("values", k.elem)?;
        ids.expect("ids", Elem::I32)?;
        skip.expect("a mask", Elem::Bool)?;
        rows.expect("the queries' rows", Elem::I32)?;
        let (t, n, heads) = (ids.rows, ids.cols, x.kv * x.per);
        let blocks = k.grid()[0];
        let shaped = fits(x, n, k.elem)
            && [q.rows, q.cols] == [t * heads, x.d]
            && k.grid() == [blocks, x.kv]
            && v.grid() == [blocks, x.kv]
            && [skip.rows, skip.cols] == [t, n * x.block]
            && [rows.rows, rows.cols] == [t, heads];
        if shaped {
            return Ok(());
        }
        Err(shape_error(format!(
            "queries [{}, {}], caches of {:?} and {:?} tiles, ids [{t}, {n}], a mask [{}, {}] in {x:?}",
            q.rows,
            q.cols,
            k.grid(),
            v.grid(),
            skip.rows,
            skip.cols
        )))
    }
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
    of.check(x)?;
    let Operands {
        q,
        k,
        v,
        ids,
        skip,
        rows,
    } = of;
    let kt = ids.cols * x.block / 32;
    let (nt, halves, at) =
        plan(x.d / 32, kt, ids.cols, k.elem).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let head = HeadOf {
        d: x.d,
        per: x.per,
        kt,
        nt,
        at,
        kv: k.elem,
        fidelity,
        halves,
        scale: x.scale.into(),
    };
    let steps = kernels(head)?;
    let out = DramTensor::alloc(alloc, q.rows, q.cols)?;
    let places = |is: fn(Part) -> bool| -> Vec<usize> {
        let of_kind = |&i: &usize| is(steps[i].0);
        (0..steps.len()).filter(of_kind).collect()
    };
    let positions = Positions {
        of,
        out: &out,
        shape: x,
        head: &head,
        tileizes: places(|part| matches!(part, Part::Tile { .. })),
        scores: places(|part| part == Part::Score),
        steps: &steps,
        slot_bytes: sizes(k.elem)?.1,
    };
    let jobs = (0..ids.rows)
        .map(|p| positions.job(p, p / units.max(1) % 2))
        .collect();
    Ok(Work {
        desc: crate::graph::OpDesc::new("attention_chosen", [q, k, v, ids, skip, rows], [&out]),
        out,
        jobs,
    })
}

/// Row `p` of tile `j` of an index tensor, to the first rows of a slot's two upper faces.
fn row_of(y: &DramTensor, p: usize, j: usize, to: u32) -> [Entry; 2] {
    let range = y.tile(p / 32, j);
    [0usize, 1].map(|f| {
        let to = to + SLOT_DATA + f as u32 * 1024;
        read_face_row(range, [p % 32, f], j * 2 + f, to)
    })
}

/// Datum `n` of a row that [`row_of`] read to `at`, as a record names its first index.
fn index(at: u32, n: usize) -> u32 {
    at + (n / 16 * 1024 + n % 16 * 4) as u32
}

/// Which way a record of [`rows_of`] moves its rows.
enum Way {
    Read,
    Write,
}

/// The record that moves `count` rows of `y`, by their indices at `idx_at`, in the tile columns `j ..`, their
/// slots from `stage_at`.
fn rows_of(
    way: Way,
    y: &DramTensor,
    idx_at: u32,
    count: usize,
    [j, cols]: [usize; 2],
    stage_at: u32,
) -> [Entry; 3] {
    let [r0, r1] = y.tensor_ref().encode();
    let (count, bound) = (count as u32, y.rows as u32);
    let (j0, cols) = (j as u32, cols as u32);
    let head = match way {
        Way::Read => record::SelectRows {
            idx_at,
            count,
            bound,
            j0,
            cols,
            stage_at,
            word: record::SelectRowsWord::default(),
        }
        .encode(),
        Way::Write => record::ScatterRows {
            idx_at,
            count,
            bound,
            j0,
            cols,
            stage_at,
            word: record::ScatterRowsWord::default(),
        }
        .encode(),
    };
    [head, r0, r1]
}

/// What the jobs of [`attention_chosen`] are made from, one a position.
struct Positions<'a> {
    of: Operands<'a>,
    out: &'a DramTensor,
    shape: &'a Shape,
    head: &'a HeadOf,
    /// A head's kernels, and which of them are its tileizes and its runs' scores.
    steps: &'a [(Part, Step)],
    tileizes: Vec<usize>,
    scores: Vec<usize>,
    /// The bytes of a block's slot.
    slot_bytes: u32,
}

/// A job's lists around its steps, every head's in turn.
struct Lists {
    gathers: Vec<Vec<Entry>>,
    scatters: Vec<Vec<Entry>>,
}

impl Positions<'_> {
    /// Position `p`'s job, its rows' indices in half `half` of their slots.
    fn job(&self, p: usize, half: usize) -> Job {
        let (Operands { ids, rows, .. }, at) = (self.of, &self.head.at);
        let none = || vec![Vec::new(); self.steps.len() * self.shape.kv];
        let mut lists = Lists {
            gathers: none(),
            scatters: none(),
        };
        for c in 0..ids.cols.div_ceil(32) {
            lists.gathers[0].extend(row_of(ids, p, c, self.id_row(c)));
        }
        lists.gathers[0].extend(row_of(rows, p, 0, at.rows[half]));
        for h in 0..self.shape.kv {
            self.move_head(h, at.rows[half], &mut lists);
        }
        let mut job = Vec::with_capacity(3 * lists.gathers.len());
        for (i, (gather, scatter)) in lists.gathers.into_iter().zip(lists.scatters).enumerate() {
            let mut step = self.steps[i % self.steps.len()].1.clone();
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
    }

    /// Where the ids of index tile `c` are read to.
    fn id_row(&self, c: usize) -> u32 {
        let (window, row) = ((c / IDS_A_WINDOW) as u32, (c % IDS_A_WINDOW) as u32);
        self.head.at.ids + window * IDS_WINDOW + row * 64
    }

    /// What key/value head `h` reads and writes; `own` is where the position's rows of the queries are
    /// named.
    fn move_head(&self, h: usize, own: u32, lists: &mut Lists) {
        let (Operands { q, skip, .. }, at) = (self.of, &self.head.at);
        let (per, dt) = (self.shape.per, self.head.dt());
        let base = h * self.steps.len();
        let its = index(own, h * per);
        // Its queries: 16 small reads a row, so while other kernels run, the head
        // before's once its last scores are made. A step's gather runs beside the kernel
        // before it.
        let queries = match h {
            0 => self.scores[0],
            _ => base - self.steps.len() + self.scores[self.scores.len() - 1] + 2,
        };
        let read = rows_of(Way::Read, q, its, per, [0, dt], at.q);
        lists.gathers[queries].extend(read);
        let write = rows_of(Way::Write, self.out, its, per, [0, dt], at.o);
        lists.scatters[base + self.steps.len() - 1].extend(write);
        for (i, (part, _)) in self.steps.iter().enumerate() {
            match *part {
                Part::Mask { b } => {
                    // The position itself: head 0's row.
                    let (row, run) = (index(own, 0), self.head.run(b));
                    let mask = rows_of(Way::Read, skip, row, 1, run, at.mask);
                    lists.gathers[base + i].extend(mask);
                }
                Part::Tile { values, b } => self.read_run(h, values, b, &mut lists.gathers),
                Part::Score | Part::Other => {}
            }
        }
    }

    /// Run `b` of head `h`'s chosen blocks of keys, or of values, spread over the steps before the one
    /// that tileizes them.
    fn read_run(&self, h: usize, values: bool, b: usize, gathers: &mut [Vec<Entry>]) {
        let tileizes = self.tileizes.len();
        // A tileize among all the job's, and its step.
        let nth = h * tileizes + b + usize::from(values) * self.head.runs();
        let step = |nth: usize| nth / tileizes * self.steps.len() + self.tileizes[nth % tileizes];
        // The tileize that last read these slots: `halves` back, in the head
        // before if need be. The very first run of a job waits for the ids.
        let earliest = match nth.checked_sub(self.head.halves) {
            Some(last) => step(last) + 2,
            None => 0,
        };
        let blocks_a_run = self.head.nt * 32 / self.shape.block;
        let first = b * blocks_a_run;
        let run = blocks_a_run.min(self.of.ids.cols - first);
        let pieces = run.div_ceil(BLOCKS_A_READ);
        let y = if values { self.of.v } else { self.of.k };
        let raw = self.head.raw(values, b);
        for (piece, step) in spread(earliest, step(nth), pieces).enumerate() {
            let i0 = first + piece * BLOCKS_A_READ;
            let count = BLOCKS_A_READ.min(first + run - i0);
            // Id `i0` of a row: in face 0 or face 1 of its index tile.
            let idx = index(self.id_row(i0 / 32), i0 % 32);
            let to = raw + (piece * BLOCKS_A_READ) as u32 * self.slot_bytes;
            gathers[step].extend(read_blocks(y, h, idx, count, to));
        }
    }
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
