//! The kernels of an attention job, for each softmax.

use std::sync::Arc;
use tt_isa::l1::SLOT_DATA;

use super::online::{online_trim, OnlineTrim, TrimFault, ONLINE_STEPS};
use super::plan::{bytes_needed, plan_slots, Slots};
use super::{shape_error, Softmax};
use crate::code::Code;
use crate::job::slot;
use crate::laid::{self, Elementwise, TakesB};
use crate::matmul::{Arithmetic, KernelForm, LiveRows, OutputTile};
use crate::memo::{Keep, KeptPrograms, Scalar};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce::{self, ReduceOp};
use crate::sfpu::Scope;
use crate::sfpu::SfpuOp;
use crate::tensor::{Result, Step};

/// What decides the kernels of a job of `heads` heads, beside the trim a gate may spoil
/// ([`online_trim`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct JobOf {
    /// The key's, the positions' and the values' tiles.
    pub(super) tiles: [usize; 3],
    pub(super) heads: usize,
    /// The rows of each head's tile row that are queries.
    pub(super) rows: usize,
    pub(super) scale: Scalar,
    pub(super) how: Arithmetic,
    pub(super) unpack_b: bool,
    pub(super) softmax: Softmax,
}

/// The kernels of a job of `heads` heads: they name only L1 addresses, so every job of
/// every step with the same tiles, heads, rows and scale shares them.
pub(super) fn kernels(job: JobOf) -> Result<Arc<Vec<Step>>> {
    static KEPT: KeptPrograms<(JobOf, OnlineTrim), Arc<Vec<Step>>> =
        KeptPrograms::new("attention kernels");
    let key = (job, online_trim(job.scale.get()));
    KEPT.get_or_try_build(key, (), |keep, &(job, trim), ()| {
        build_kernels(keep, &job, trim).map(Arc::new)
    })
}

fn build_kernels(keep: &Keep, job: &JobOf, trim: OnlineTrim) -> Result<Vec<Step>> {
    let kv_slot = job.how.route.b_slot();
    let at = plan_slots(job.tiles, job.heads, kv_slot, job.softmax)
        .ok_or_else(|| shape_error("the job does not fit L1"))?;
    // The job's slots, up to its last: what the op reaches in `DATA` (`trace::OpRecord::l1_top`).
    // Its products' and reductions' own layouts note far less, and a busy unit's weight prefetch
    // lands above the highest top the ops before its product noted (`Session::busy_start`): left
    // out, a 1.7B step at 512 positions read `B` over its own `K` and `V` slots and chose other
    // tokens (found 2026-10-26, `silicon_bench_models::traced_generation`, 256-token prompt).
    crate::l1::note_planned_top(
        crate::l1::arena().base + bytes_needed(job.tiles, job.heads, kv_slot, job.softmax),
    );
    let of = Builder { keep, job, at };
    match job.softmax {
        Softmax::Clamped => of.clamped(),
        Softmax::BiasSink => of.with_sinks(),
        Softmax::BiasPartials { row_mask, .. } => of.partials(mask_rows(row_mask)),
        Softmax::Online { row_mask } => of.online(mask_rows(row_mask), trim),
        Softmax::Gradient => of.gradient(),
    }
}

/// How a mask of a row a query (`row_mask`), or of one row for all, meets the scores.
fn mask_rows(row_mask: bool) -> Broadcast {
    if row_mask {
        Broadcast::None
    } else {
        Broadcast::Row
    }
}

const NO_SCALARS: [f32; 2] = [0.0; 2];

/// The steps the softmaxes are made of, over one job's slots.
struct Builder<'a> {
    keep: &'a Keep,
    job: &'a JobOf,
    at: Slots,
}

impl Builder<'_> {
    /// What every step computes of a tile, unless it says otherwise: the heads' rows.
    fn rows(&self) -> Scope {
        Scope::rows(self.job.rows as u32)
    }

    fn product(
        &self,
        outputs: Vec<OutputTile>,
        tiles: [usize; 3],
        b_transposed: bool,
    ) -> Result<Step> {
        let form = KernelForm {
            b_transposed,
            live: LiveRows::for_rows(self.job.rows),
            ..KernelForm::PLAIN
        };
        laid::product(self.keep, &outputs, tiles, self.job.how, form).map_err(shape_error)
    }

    /// The first tile of head `i`'s keys or values, of `tiles` a head: an online job's heads share one
    /// block of them.
    fn kv_from(&self, i: usize, tiles: usize) -> usize {
        match self.job.softmax {
            Softmax::Online { .. } | Softmax::Gradient => 0,
            _ => i * tiles,
        }
    }

    /// `S = q K^T` at `to`: head `i`'s output tile `j` accumulates `K` tile `kk` of its `q` row with its
    /// key tile `(kk, j)` of `K^T`, as `record::GATHER` lays them.
    fn scores(&self, to: u32) -> Result<Step> {
        let [kt, nt, _] = self.job.tiles;
        let (g, at, kv_slot) = (self.job.heads, &self.at, self.job.how.route.b_slot());
        let mut outputs = Vec::with_capacity(g * nt);
        for i in 0..g {
            let keys = self.kv_from(i, kt * nt);
            outputs.extend((0..nt).map(|j| {
                OutputTile {
                    pairs: (0..kt)
                        .map(|kk| {
                            let key = at.k + (keys + kk * nt + j) as u32 * kv_slot;
                            (slot(at.q, i * kt + kk), key)
                        })
                        .collect(),
                    out: slot(to, i * nt + j) + SLOT_DATA,
                }
            }));
        }
        self.product(outputs, [1, kt, g * nt], self.job.unpack_b)
    }

    /// `O = P V`, `P` at `weights`: `K` tile `kk` of head `i`'s output tile `j` is its value tile
    /// `(kk, j)`.
    fn context(&self, weights: u32) -> Result<Step> {
        let [_, nt, dvt] = self.job.tiles;
        let (g, at, kv_slot) = (self.job.heads, &self.at, self.job.how.route.b_slot());
        let mut outputs = Vec::with_capacity(g * dvt);
        for i in 0..g {
            let values = self.kv_from(i, nt * dvt);
            outputs.extend((0..dvt).map(|j| {
                OutputTile {
                    pairs: (0..nt)
                        .map(|kk| {
                            let value = at.v + (values + kk * dvt + j) as u32 * kv_slot;
                            (slot(weights, i * nt + kk), value)
                        })
                        .collect(),
                    out: slot(at.o, i * dvt + j) + SLOT_DATA,
                }
            }));
        }
        self.product(outputs, [1, nt, g * dvt], false)
    }

    /// The product at `to` of the `inner` tiles a tile row at `a` with a matrix of `cols` tile columns, whose tile
    /// `(kk, j)` is in the slot `b` gives.
    fn rows_by(
        &self,
        a: u32,
        [inner, cols]: [usize; 2],
        b: impl Fn(usize, usize) -> u32,
        b_transposed: bool,
        to: u32,
    ) -> Result<Step> {
        let g = self.job.heads;
        let tile = |i: usize, j: usize| OutputTile {
            pairs: (0..inner)
                .map(|kk| (slot(a, i * inner + kk), b(kk, j)))
                .collect(),
            out: slot(to, i * cols + j) + SLOT_DATA,
        };
        let outputs = (0..g)
            .flat_map(|i| (0..cols).map(move |j| (i, j)))
            .map(|(i, j)| tile(i, j))
            .collect();
        self.product(outputs, [1, inner, g * cols], b_transposed)
    }

    /// [`Softmax::Gradient`]'s, each step the op `burn_tt::attention`'s backward pass composes, on the same
    /// values in the same order. The keys and values lie as `K^T` and `V^T` are read, a tile's own data
    /// untransposed: so the last product reads the keys from the same slots.
    fn gradient(&self) -> Result<Vec<Step>> {
        let (at, [kt, nt, dvt]) = (&self.at, self.job.tiles);
        let tiles = self.job.heads * nt;
        let kv_slot = self.job.how.route.b_slot();
        let (rows, none, col) = (self.rows(), Broadcast::None, Broadcast::Col);
        let scale = self.job.scale.get();
        let scale_mask = (kind_sfpu::SCALE_MASK_FILL, [scale, f32::NEG_INFINITY]);
        let plain = |kind| (kind, NO_SCALARS);
        let key = |kk: usize, j: usize| at.k + (kk * nt + j) as u32 * kv_slot;
        let value = |kk: usize, j: usize| at.v + (kk * nt + j) as u32 * kv_slot;
        // `P a` takes the mask's slots, free by then, and its sums the maxima's.
        let (along, weighed, mean) = (at.s, at.mask, at.max);
        let by_column = |kind, from, out| self.each_head(rows, plain(kind), col, nt, from, out);
        Ok(vec![
            self.rows_by(at.q, [kt, nt], key, true, at.s)?,
            self.each(scale_mask, none, tiles, &[at.s, at.mask], at.t)?,
            self.reduce(ReduceOp::Max, Some(-f32::MAX), at.t, at.max)?,
            by_column(kind_sfpu::SUB_EXP, [at.t, at.max], at.s)?,
            self.reduce(ReduceOp::Sum, Some(f32::MIN_POSITIVE), at.s, at.sum)?,
            by_column(kind_sfpu::DIV, [at.s, at.sum], at.t)?,
            self.rows_by(at.grad, [dvt, nt], value, true, along)?,
            self.each(
                plain(crate::kind::MUL),
                none,
                tiles,
                &[at.t, along],
                weighed,
            )?,
            self.reduce(ReduceOp::Sum, None, weighed, mean)?,
            by_column(crate::kind::SUB, [along, mean], at.s)?,
            self.each(plain(crate::kind::MUL), none, tiles, &[at.t, at.s], at.s)?,
            self.each(
                (crate::kind::MUL_SCALAR, [scale, 0.0]),
                none,
                tiles,
                &[at.s],
                at.s,
            )?,
            self.rows_by(at.s, [nt, kt], |j, kk| key(kk, j), false, at.o)?,
        ])
    }

    /// `code` over `tiles` tiles: of one to three operands, `from` their first slots.
    fn elementwise(
        &self,
        (operands, code): (sk::Operands, Code),
        tiles: usize,
        from: &[u32],
        takes_b: TakesB,
        out: u32,
    ) -> Result<Step> {
        let step = Elementwise {
            operands,
            code,
            tiles,
            a: from[0],
            b: from.get(1).copied(),
            c: from.get(2).copied(),
            out,
            takes_b,
        };
        step.step(self.keep, None).map_err(shape_error)
    }

    /// Any kind over `tiles` tiles, computing the heads' rows.
    fn each(
        &self,
        (kind, scalars): (SfpuOp, [f32; 2]),
        bcast: Broadcast,
        tiles: usize,
        from: &[u32],
        out: u32,
    ) -> Result<Step> {
        let code = laid::code_of(kind, scalars, bcast, self.rows()).map_err(shape_error)?;
        self.elementwise(code, tiles, from, TakesB::of(bcast), out)
    }

    /// A kind over every head's `tiles` tiles in turn, computing `scope`: a column is one slot a head's,
    /// any other `B` a run of `tiles` that every head reads (the mask).
    fn each_head(
        &self,
        scope: Scope,
        (kind, scalars): (SfpuOp, [f32; 2]),
        bcast: Broadcast,
        tiles: usize,
        from: [u32; 2],
        out: u32,
    ) -> Result<Step> {
        let code = laid::code_of(kind, scalars, bcast, scope).map_err(shape_error)?;
        let takes_b = match bcast {
            Broadcast::Col => TakesB::OneARun(tiles),
            _ => TakesB::SameRun(tiles),
        };
        self.elementwise(code, self.job.heads * tiles, &from, takes_b, out)
    }

    /// A head's `nt` scores into its own output slot.
    fn reduce(&self, op: ReduceOp, clamp: Option<f32>, from: u32, out: u32) -> Result<Step> {
        let nt = self.job.tiles[1];
        let planned = reduce::plan_layout(self.job.heads, nt).map_err(shape_error)?;
        let layout = reduce::Layout {
            in_at: from,
            out_at: out,
            ..planned
        };
        // Only the row groups of the head's rows: the reduction and its clamp leave the others.
        let (inputs, mut fin) = reduce::math_programs_rows(op, nt, 32, self.job.rows as u32);
        if let Some(clamp) = clamp {
            let clamp = crate::sfpu::ops::exact_in_place(
                kind_sfpu::CLAMP_MIN,
                [clamp, 0.0],
                sk::OUT_ROW,
                self.rows(),
            )
            .ok_or_else(|| shape_error("a reduction's clamp is no exact kind"))?;
            fin.extend(clamp);
        }
        // A gradient's in loops: a training step's trace holds its kernels beside hundreds of others, and with
        // 42 KB a unit for 27 its plan did not fit the program cache (24 layers of SmolLM2-1.7B, `1798865354`).
        let programs = match self.job.softmax {
            Softmax::Gradient => self
                .keep
                .programs(reduce::roles_code(&layout, &inputs, &fin)),
            _ => self.keep.plain(reduce::roles(&layout, &inputs, &fin)),
        };
        Ok(Step::kernel(programs, layout.init, None))
    }

    /// [`Softmax::Clamped`]'s: the scores, scaled and masked, their maximum, exponentials, sum, quotient,
    /// and the context.
    fn clamped(&self) -> Result<Vec<Step>> {
        let (at, nt, rows) = (&self.at, self.job.tiles[1], self.rows());
        let scale_mask = (
            kind_sfpu::SCALE_MASK_FILL,
            [self.job.scale.get(), f32::NEG_INFINITY],
        );
        let (sub_exp, div) = (
            (kind_sfpu::SUB_EXP, NO_SCALARS),
            (kind_sfpu::DIV, NO_SCALARS),
        );
        let (row, col) = (Broadcast::Row, Broadcast::Col);
        Ok(vec![
            self.scores(at.s)?,
            self.each_head(rows, scale_mask, row, nt, [at.s, at.mask], at.t)?,
            self.reduce(ReduceOp::Max, Some(-f32::MAX), at.t, at.max)?,
            self.each_head(rows, sub_exp, col, nt, [at.t, at.max], at.s)?,
            self.reduce(ReduceOp::Sum, Some(f32::MIN_POSITIVE), at.s, at.sum)?,
            self.each_head(rows, div, col, nt, [at.s, at.sum], at.t)?,
            self.context(at.t)?,
        ])
    }

    /// `s = q K^T * scale + bias`, masked, at `t`: one head's.
    fn biased_scores(&self, mask: Broadcast) -> Result<[Step; 4]> {
        let (at, nt) = (&self.at, self.job.tiles[1]);
        let scaled = (crate::kind::MUL_SCALAR, [self.job.scale.get(), 0.0]);
        let biased = (crate::kind::ADD, NO_SCALARS);
        let masked = (kind_sfpu::MASK_FILL, [f32::NEG_INFINITY, 0.0]);
        Ok([
            self.scores(at.s)?,
            self.each(scaled, Broadcast::None, nt, &[at.s], at.t)?,
            self.each(biased, Broadcast::None, nt, &[at.t, at.bias], at.s)?,
            self.each(masked, mask, nt, &[at.s, at.mask], at.t)?,
        ])
    }

    /// [`Softmax::BiasPartials`]'s, one head: the steps
    /// `tt_models::attention_sinks::attention_sinks_flash`'s block part runs, on the same values in the
    /// same order; `P` is the exponentials, in `s`.
    fn partials(&self, mask: Broadcast) -> Result<Vec<Step>> {
        let (at, nt) = (&self.at, self.job.tiles[1]);
        let sub_exp = (kind_sfpu::SUB_EXP, NO_SCALARS);
        let mut steps = Vec::with_capacity(8);
        steps.extend(self.biased_scores(mask)?);
        steps.extend([
            // The block's maximum, clamped below at `-f32::MAX` (a block all masked: `p` 0, not NaN).
            self.reduce(ReduceOp::Max, Some(-f32::MAX), at.t, at.max)?,
            self.each(sub_exp, Broadcast::Col, nt, &[at.t, at.max], at.s)?,
            self.reduce(ReduceOp::Sum, None, at.s, at.sum)?,
            self.context(at.s)?,
        ]);
        Ok(steps)
    }

    /// [`Softmax::BiasSink`]'s, one head (`plan_slots`): each step the op a model's composition runs, on
    /// the same values in the same order.
    fn with_sinks(&self) -> Result<Vec<Step>> {
        let (at, nt) = (&self.at, self.job.tiles[1]);
        let col =
            |kind, from: &[u32], out| self.each((kind, NO_SCALARS), Broadcast::None, 1, from, out);
        let (sub_exp, div) = (
            (kind_sfpu::SUB_EXP, NO_SCALARS),
            (kind_sfpu::DIV, NO_SCALARS),
        );
        let mut steps = Vec::with_capacity(13);
        steps.extend(self.biased_scores(Broadcast::Row)?);
        steps.extend([
            // The row's maximum, then `max_pair` with the sink: `mask_where(max < sink, sink)`.
            self.reduce(ReduceOp::Max, None, at.t, at.max)?,
            col(kind_sfpu::LT, &[at.max, at.sink], at.lt)?,
            col(kind_sfpu::MASK_WHERE, &[at.max, at.lt, at.sink], at.top)?,
            // `e = exp(s - top)`, its sum, plus `exp(sink - top)`, then `e / denom`.
            self.each(sub_exp, Broadcast::Col, nt, &[at.t, at.top], at.s)?,
            self.reduce(ReduceOp::Sum, None, at.s, at.sum)?,
            col(kind_sfpu::SUB_EXP, &[at.sink, at.top], at.se)?,
            col(crate::kind::ADD, &[at.sum, at.se], at.max)?,
            self.each(div, Broadcast::Col, nt, &[at.s, at.max], at.t)?,
            self.context(at.t)?,
        ]);
        Ok(steps)
    }

    /// [`Softmax::Online`]'s, in [`ONLINE_STEPS`]' order: the block's part, each parity's combine, the
    /// state's start, each parity's result.
    fn online(&self, mask: Broadcast, trim: OnlineTrim) -> Result<Vec<Step>> {
        let mut steps = self.online_part(mask, trim)?;
        for parity in 0..2 {
            steps.extend(self.online_combine(parity, trim)?);
        }
        steps.extend(self.online_start()?);
        for parity in 0..2 {
            steps.extend(self.online_result(parity)?);
        }
        debug_assert_eq!(steps.len(), ONLINE_STEPS.result[1] + 2);
        Ok(steps)
    }

    /// A block's own part: its scores, maximum, exponentials, sum and context.
    fn online_part(&self, mask: Broadcast, trim: OnlineTrim) -> Result<Vec<Step>> {
        let (at, g, [kt, nt, _]) = (&self.at, self.job.heads, self.job.tiles);
        let rows = self.rows();
        let scaled = (crate::kind::MUL_SCALAR, [self.job.scale.get(), 0.0]);
        let masked = (kind_sfpu::MASK_FILL, [f32::NEG_INFINITY, 0.0]);
        let sub_exp = (kind_sfpu::SUB_EXP, NO_SCALARS);
        // The trim ([`OnlineTrim`]): with the scale folded into the queries, the products land in
        // `t`, where the scale's step would have put the scaled scores. That step is then not a block's:
        // it scales the queries in place once a chain, before its first block's products
        // (`(q s) k = (q k) s` exactly for `s` a power of two).
        let (scores, tiles, from, to) = match trim.fold_scale {
            true => (at.t, g * kt, at.q, at.q),
            false => (at.s, g * nt, at.s, at.t),
        };
        // The exponentials take arguments known `<= 0`.
        let of_nonpositive = rows.nonpositive_exponents();
        Ok(vec![
            self.scores(scores)?,
            self.each(scaled, Broadcast::None, tiles, &[from], to)?,
            self.each_head(rows, masked, mask, nt, [at.t, at.mask], at.s)?,
            // The block's maximum, clamped below at `-f32::MAX` (a block all masked: `p` 0).
            self.reduce(ReduceOp::Max, Some(-f32::MAX), at.s, at.max)?,
            self.each_head(
                of_nonpositive,
                sub_exp,
                Broadcast::Col,
                nt,
                [at.s, at.max],
                at.t,
            )?,
            self.reduce(ReduceOp::Sum, None, at.t, at.sum)?,
            self.context(at.t)?,
        ])
    }

    /// The combine that reads the state of parity `p` and writes the other's. Its column steps compute
    /// column 0 alone, which is all their readers read (a column broadcast, or the next block's column
    /// steps), and its exponentials take arguments known `<= 0` ([`OnlineTrim`]).
    fn online_combine(&self, p: usize, trim: OnlineTrim) -> Result<[Step; 10]> {
        let (at, g, dvt) = (&self.at, self.job.heads, self.job.tiles[2]);
        let rows = self.rows();
        let column = rows.column_zero();
        let col = |kind, from: &[u32], out| {
            let code = laid::code_of(kind, NO_SCALARS, Broadcast::None, column);
            self.elementwise(code.map_err(shape_error)?, g, from, TakesB::Each, out)
        };
        let (m_in, m_out) = (at.mm[p], at.mm[1 - p]);
        // Every column of the `O` rescale is read, and every head has its own `c`: the two faults.
        let (scope, c) = match trim.wrong {
            Some(TrimFault::RescaleInOneColumn) => (column, TakesB::OneARun(dvt)),
            Some(TrimFault::FirstHeadsRescale) => (rows, TakesB::One),
            None => (rows, TakesB::OneARun(dvt)),
        };
        let own = TakesB::OneARun;
        Ok([
            // `M' = max_pair(M, m_b)`: `mask_where(M < m_b, m_b)`.
            col(kind_sfpu::LT, &[m_in, at.max], at.lt)?,
            col(kind_sfpu::MASK_WHERE, &[m_in, at.lt, at.max], m_out)?,
            // `a` and `c`, made whole tiles here, once a head.
            self.whole_exp([m_in, m_out], at.top)?,
            self.whole_exp([at.max, m_out], at.se)?,
            // `O' = O a + o_b c` (the scores' runs free by now: `x` in `s`, `y` in `t`), each
            // head's whole `c` and `a` held over its run.
            self.times_held(scope, dvt, [at.o, at.se], c, at.s)?,
            self.times_held(rows, dvt, [at.os[p], at.top], own(dvt), at.t)?,
            self.each(
                (crate::kind::ADD, NO_SCALARS),
                Broadcast::None,
                g * dvt,
                &[at.s, at.t],
                at.os[1 - p],
            )?,
            // `L' = L a + l_b c`: column steps.
            self.times_held(column, 1, [at.sum, at.se], own(1), at.x1)?,
            self.times_held(column, 1, [at.ls[p], at.top], own(1), at.y1)?,
            col(crate::kind::ADD, &[at.x1, at.y1], at.ls[1 - p])?,
        ])
    }

    /// `exp(a - b)` of a column a head, `a <= b`, its result then copied from column 0 into every column
    /// ([`crate::sfpu::Program::broadcast_col0`], raw bits): a whole tile its readers need not broadcast
    /// again, tile by tile ([`OnlineTrim`]).
    fn whole_exp(&self, from: [u32; 2], out: u32) -> Result<Step> {
        let scope = self.rows().column_zero().nonpositive_exponents();
        let (operands, code) =
            laid::code_of(kind_sfpu::SUB_EXP, NO_SCALARS, Broadcast::None, scope)
                .map_err(shape_error)?;
        let mut spread = crate::sfpu::Program::over(scope);
        spread.broadcast_col0(sk::OUT_ROW);
        let code = (operands, code.then(spread.finish_code()));
        self.elementwise(code, self.job.heads, &from, TakesB::Each, out)
    }

    /// The product of `a`, `tiles` of them a head, by the whole tiles `b` (from [`Self::whole_exp`]),
    /// each held over the tiles `takes_b` says.
    fn times_held(
        &self,
        scope: Scope,
        tiles: usize,
        from: [u32; 2],
        takes_b: TakesB,
        out: u32,
    ) -> Result<Step> {
        let code = laid::code_of(crate::kind::MUL, NO_SCALARS, Broadcast::None, scope)
            .map_err(shape_error)?;
        self.elementwise(code, self.job.heads * tiles, &from, takes_b, out)
    }

    /// The state before a chain's first block: `M = -f32::MAX`, `O = L = 0`.
    fn online_start(&self) -> Result<[Step; 3]> {
        let (at, g, dvt) = (&self.at, self.job.heads, self.job.tiles[2]);
        let fill = |value: f32, tiles: usize, out: u32| {
            let fill = (kind_sfpu::FILL, [value, 0.0]);
            self.each(fill, Broadcast::None, tiles, &[at.max], out)
        };
        Ok([
            fill(-f32::MAX, g, at.mm[0])?,
            fill(0.0, g * dvt, at.os[0])?,
            fill(0.0, g, at.ls[0])?,
        ])
    }

    /// `O / max(L, f32::MIN_POSITIVE)` of the state of parity `p`, into the scores' slots.
    fn online_result(&self, p: usize) -> Result<[Step; 2]> {
        let (at, g, dvt) = (&self.at, self.job.heads, self.job.tiles[2]);
        let clamp = (kind_sfpu::CLAMP_MIN, [f32::MIN_POSITIVE, 0.0]);
        let div = (kind_sfpu::DIV, NO_SCALARS);
        let quotient = [at.os[p], at.x1];
        Ok([
            self.each(clamp, Broadcast::None, g, &[at.ls[p]], at.x1)?,
            self.each_head(self.rows(), div, Broadcast::Col, dvt, quotient, at.s)?,
        ])
    }
}
