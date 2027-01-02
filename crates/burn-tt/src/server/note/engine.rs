//! The engine of a noted step: every op written down with all it was given, nothing computed.

use std::fmt::Write;

use tt_kernels::matmul::Fidelity;
use tt_kernels::session::BatchedLayout;
use tt_kernels::sfpu::approx::MathMode;
use tt_kernels::sfpu::norm::Statistic;
use tt_kernels::tensor::{Block, BlockMove, Elem, Eltwise, ResultAs};

use super::reads_number;
use crate::error::TtError;
use crate::server::engine::{
    AttentionOps, BufferOps, CacheOps, EltwiseOps, EngineInfo, MatmulOps, MoeOps, PlacementOps,
    ReduceOps, RoundedOps, RowOps, RowWriteOps, StagedOps, TopKOps,
};
use crate::server::{
    unsupported, AttentionGradient, AttentionOperands, BlockArg, BoundedAttention, BoundedSegment,
    BufferId, DeltaJobs, Engine, Float, GroupedFilter, GroupedMoe, GroupedProduct, HalfCast,
    HyperBoundary, IndexShape, MatmulArg, NormBlocks, OnlineAttention, PartialsAttention,
    PartialsOperands, PowArg, Rounding, RoutedProduct, RowsAttention, SortedBuffers, Update, Zeros,
};

/// A buffer an op made, with its `[rows, cols]`.
type Made = (BufferId, [usize; 2]);

/// See the module. An op of [`Engine`] that is not here has its default, which refuses it:
/// a step that needs it is refused by name.
pub(super) struct NoteEngine {
    text: String,
    /// The shapes the op under way is to make.
    dims: Vec<[usize; 2]>,
    /// The number of the op under way, if it can read it from GDDR.
    number: Option<u32>,
    answers: Answers,
    results: usize,
}

/// What the device says about itself, which a step may ask.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Answers {
    pub(super) math: MathMode,
    pub(super) batched_layout: bool,
    pub(super) linked_units: usize,
    /// Whether it has the ops that read their number from GDDR, and runs a number built in by the same
    /// arithmetic.
    pub(crate) reads_numbers: bool,
}

impl Answers {
    pub(crate) fn of(engine: &dyn Engine) -> Self {
        Answers {
            math: engine.math_mode(),
            batched_layout: engine.supports_batched_layout(),
            linked_units: engine.linked_units(),
            reads_numbers: engine.reads_numbers(),
        }
    }
}

impl NoteEngine {
    pub(super) fn new(answers: Answers) -> Self {
        NoteEngine {
            text: String::new(),
            dims: Vec::new(),
            number: None,
            answers,
            results: 0,
        }
    }

    /// Write the next op, which makes buffers of `dims`, after `text`.
    pub(super) fn begin(&mut self, text: String, dims: &[[usize; 2]]) {
        self.text = text;
        self.dims.clear();
        self.dims.extend_from_slice(dims);
        self.number = None;
    }

    /// The text with the op, and the op's number if it is one that may change.
    pub(super) fn end(&mut self) -> (String, Option<u32>) {
        (std::mem::take(&mut self.text), self.number.take())
    }

    /// Count `n` more results: the first's index.
    pub(super) fn made(&mut self, n: usize) -> usize {
        let first = self.results;
        self.results += n;
        first
    }

    fn call(&mut self, op: &str, given: std::fmt::Arguments<'_>) {
        let _ = write!(self.text, " {op}{given}");
    }

    /// An element-wise op: its numbers by their bits, or left out where the op may read it.
    fn eltwise_call(
        &mut self,
        name: &str,
        op: Eltwise,
        alone: bool,
        given: std::fmt::Arguments<'_>,
    ) -> Result<Made, TtError> {
        let (kind, one, two) = (op.kind, op.scalar.to_bits(), op.scalar2.to_bits());
        if alone && self.answers.reads_numbers && self.number.is_none() && reads_number(&op) {
            self.number = Some(one);
            self.call(name, format_args!("({kind:#x}, a number, {given})"));
        } else {
            self.call(
                name,
                format_args!("({kind:#x}, {one:#x}, {two:#x}, {given})"),
            );
        }
        Made::of(&self.dims)
    }
}

/// What an engine's op returns, of the shapes its caller expects. The buffers are numbered by the caller.
trait Results: Sized {
    fn of(dims: &[[usize; 2]]) -> Result<Self, TtError>;
}

impl Results for Made {
    fn of(dims: &[[usize; 2]]) -> Result<Self, TtError> {
        let first = dims.first().ok_or_else(unsupported)?;
        Ok((BufferId::NONE, *first))
    }
}

impl Results for Vec<Made> {
    fn of(dims: &[[usize; 2]]) -> Result<Self, TtError> {
        Ok(dims.iter().map(|&d| (BufferId::NONE, d)).collect())
    }
}

impl Results for [Made; 2] {
    fn of(dims: &[[usize; 2]]) -> Result<Self, TtError> {
        match dims {
            [a, b] => Ok([(BufferId::NONE, *a), (BufferId::NONE, *b)]),
            _ => Err(unsupported()),
        }
    }
}

impl Results for SortedBuffers {
    fn of(dims: &[[usize; 2]]) -> Result<Self, TtError> {
        Ok(SortedBuffers {
            keys: Made::of(dims)?,
            indices: dims.get(1).map(|&d| (BufferId::NONE, d)),
        })
    }
}

/// Each op as [`NoteEngine::call`] writes it: its name and its arguments.
macro_rules! noted {
    ($part:ident {
        $($op:ident($($arg:ident: $ty:ty),* $(,)?) -> $made:ty;)*
    }) => {
        impl $part for NoteEngine {
            $(fn $op(&mut self, $($arg: $ty),*) -> Result<$made, TtError> {
                self.call(stringify!($op), format_args!("{:?}", ($(&$arg,)*)));
                Results::of(&self.dims)
            })*
        }
    };
}

impl BufferOps for NoteEngine {
    // The values are in the note already (`super::from_host`).
    fn upload(&mut self, _: &[f32], _: usize, _: usize) -> Result<BufferId, TtError> {
        self.call("upload", format_args!(""));
        Ok(BufferId::NONE)
    }
    fn upload_bf16(&mut self, _: &[u16], _: usize, _: usize) -> Result<BufferId, TtError> {
        self.call("upload_bf16", format_args!(""));
        Ok(BufferId::NONE)
    }
    fn upload_bits(
        &mut self,
        _: &[u32],
        _: usize,
        _: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        self.call("upload_bits", format_args!("({elem:?})"));
        Ok(BufferId::NONE)
    }
    fn metadata(&mut self, _: &[u32], _: [usize; 2], elem: Elem) -> Result<BufferId, TtError> {
        self.call("metadata", format_args!("({elem:?})"));
        Ok(BufferId::NONE)
    }
    fn random_dram(
        &mut self,
        _: [usize; 2],
        _: crate::random::Draw,
        _: u64,
    ) -> Result<Made, TtError> {
        Err(TtError::unsupported(
            "random numbers, which every replay would draw alike",
        ))
    }
    fn cast_float(&mut self, id: BufferId, to: Float) -> Result<Made, TtError> {
        self.call("cast_float", format_args!("({id}, {to:?})"));
        Results::of(&self.dims)
    }
    fn cast_block(&mut self, a: BlockArg, to: Float) -> Result<Made, TtError> {
        self.call("cast_block", format_args!("({a:?}, {to:?})"));
        Results::of(&self.dims)
    }
    fn cast_f16(&mut self, id: BufferId, how: HalfCast) -> Result<Made, TtError> {
        self.call("cast_f16", format_args!("({id}, {how:?})"));
        Results::of(&self.dims)
    }
    fn zeros_dram(&mut self, dims: [usize; 2], elem: Elem) -> Result<Made, TtError> {
        self.call("zeros_dram", format_args!("({dims:?}, {elem:?})"));
        Results::of(&self.dims)
    }
}

impl EltwiseOps for NoteEngine {
    fn eltwise_spread(
        &mut self,
        op: Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<Made, TtError> {
        let given = format_args!("{a}, {b:?}, {c:?}, {spread:?}");
        self.eltwise_call("eltwise_spread", op, false, given)
    }
    fn eltwise_op(
        &mut self,
        op: Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<Made, TtError> {
        let alone = b.is_none() && c.is_none();
        self.eltwise_call("eltwise_op", op, alone, format_args!("{a}, {b:?}, {c:?}"))
    }
    fn eltwise_blocks(
        &mut self,
        op: Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<Made, TtError> {
        let alone = b.is_none() && c.is_none();
        let given = format_args!("{a:?}, {b:?}, {c:?}");
        self.eltwise_call("eltwise_blocks", op, alone, given)
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        out: Float,
    ) -> Result<Made, TtError> {
        let given = format_args!("({x:?}, {cos:?}, {sin:?}, {head}, {out:?})");
        self.call("rope_blocks", given);
        Results::of(&self.dims)
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<Made, TtError> {
        self.call("pow", format_args!("({x}, {y:?})"));
        Results::of(&self.dims)
    }
}

impl RoundedOps for NoteEngine {
    fn eltwise_op_as(
        &mut self,
        op: Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        round: Rounding,
    ) -> Result<Made, TtError> {
        let alone = b.is_none() && c.is_none();
        let given = format_args!("{a}, {b:?}, {c:?}, {round:?}");
        self.eltwise_call("eltwise_op_as", op, alone, given)
    }
    fn eltwise_blocks_as(
        &mut self,
        op: Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        round: Rounding,
    ) -> Result<Made, TtError> {
        let alone = b.is_none() && c.is_none();
        let given = format_args!("{a:?}, {b:?}, {c:?}, {round:?}");
        self.eltwise_call("eltwise_blocks_as", op, alone, given)
    }
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        out: Float,
    ) -> Result<Made, TtError> {
        self.call(
            "rms_norm_as",
            format_args!("({a}, {gamma:?}, {eps:?}, {out:?})"),
        );
        Results::of(&self.dims)
    }
}

impl StagedOps for NoteEngine {
    fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
        Err(TtError::unsupported("a product computed through the host"))
    }
}

noted!(PlacementOps {
    cast_bfp(id: BufferId, format: Option<tt_kernels::bfp::BfpFormat>) -> Made;
    cast_bf16_storage(id: BufferId, how: HalfCast) -> Made;
    sum_cards(a: BufferId) -> Made;
});

noted!(MatmulOps {
    matmul_dram(a: MatmulArg, b: MatmulArg) -> Made;
    matmul_dram_as(
        a: MatmulArg, b: MatmulArg, out: ResultAs,
    ) -> Made;
    matmul_dram_at(
        a: MatmulArg, b: MatmulArg, fidelity: Fidelity,
    ) -> Made;
    matmul_dram_batched_at(
        a: BufferId, b: BufferId, items: &[(Block, Block)], mkn: [usize; 3], fidelity: Fidelity,
    ) -> Made;
    matmul_dram_batched(
        a: BufferId, b: BufferId, items: &[(Block, Block)], mkn: [usize; 3],
    ) -> Made;
    matmul_dram_batched_layout(
        a: BufferId, b: BufferId, items: &[(Block, Block)], mkn: [usize; 3], layout: BatchedLayout,
    ) -> Made;
});

noted!(AttentionOps {
    delta_rule(
        operands: [BufferId; 6], update: Update, jobs: &DeltaJobs<tt_kernels::delta_rule::Item>,
    ) -> Vec<Made>;
    delta_blocks(
        operands: [BufferId; 8], update: Update, jobs: &DeltaJobs<tt_kernels::delta_blocks::Item>,
    ) -> Vec<Made>;
    delta_blocks_raw(operands: [BufferId; 6], update: Update, dims: [usize; 4]) -> Vec<Made>;
    attention_rows(
        of: AttentionOperands, sinks: Option<[BufferId; 2]>, asked: &RowsAttention,
    ) -> Made;
    attention_gradient(
        of: AttentionOperands, grad: BufferId, asked: &AttentionGradient,
    ) -> Vec<Made>;
    attention_online(of: AttentionOperands, asked: &OnlineAttention) -> Made;
    attention_bounded(q: BufferId, segments: &[BoundedSegment], asked: &BoundedAttention) -> Made;
    attention_partials(of: PartialsOperands, asked: &PartialsAttention) -> Made;
});

noted!(CacheOps {
    attention_chosen(
        buffers: [BufferId; 5], shape: tt_kernels::chosen_attention::Shape, t: usize,
    ) -> Made;
    take_blocks(cache: BufferId, ids: BufferId, d: usize) -> Made;
    causal_conv(
        operands: [BufferId; 3],
        x_cols: Option<tt_kernels::causal_conv::Cols>, dilation: usize, epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Made;
    conv_carry(
        operands: [BufferId; 3],
        x_cols: Option<tt_kernels::causal_conv::Cols>,
    ) -> Made;
});

noted!(RowOps {
    repack(a: BufferId, sources: &[[usize; 2]], dims: [usize; 2]) -> Made;
    copy_blocks(a: BufferId, moves: &[BlockMove], dims: [usize; 2]) -> Made;
    gather_indexed(input: BufferId, indices: BufferId) -> Made;
    select_rows(table: BufferId, indices: BufferId, block: usize) -> Made;
    select_taps(table: BufferId, indices: BufferId, zero_row: bool) -> Made;
    select_tile_rows(table: BufferId, indices: BufferId) -> Made;
    repack_many(
        inputs: &[BufferId], sources: &[(usize, [usize; 2])], dims: [usize; 2],
    ) -> Made;
    fold_row(a: BufferId, dims: [usize; 2], fill: u32) -> Made;
    spread_cols(a: BufferId) -> Made;
    split_row(a: BufferId, s: tt_kernels::tensor::RowSplit) -> Made;
    read_view(a: BufferId, first_col: usize, rows: usize, cols: usize) -> Made;
    gather_rows(sources: &[BufferId], rows: &[(usize, usize)], cols: usize) -> Made;
    pick_columns(input: BufferId, indices: BufferId) -> Made;
    slice_rows(a: BufferId, first: usize, rows: usize) -> Made;
});

noted!(RowWriteOps {
    rows_add(t: BufferId, indices: &[usize], value: BufferId) -> Made;
    select_add_rows(t: BufferId, indices: BufferId, value: BufferId) -> Made;
    assign_rows(t: BufferId, value: BufferId, rows: &[(usize, usize)]) -> Made;
    scatter_rows(table: BufferId, indices: BufferId, values: BufferId, at: IndexShape) -> Made;
});

noted!(ReduceOps {
    pool_bf16(
        a: BufferId, windows: &[Vec<[usize; 2]>], divisors: &[usize], dims: [usize; 2],
    ) -> Made;
    sum_rows(a: BufferId) -> Made;
    reduce(
        a: BufferId, op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis, then: tt_kernels::tensor::ReduceThen, reorder: bool,
    ) -> Made;
    scan(a: BufferId, op: tt_kernels::sfpu::scan::ScanOp) -> Made;
    rms(a: BufferId, eps: f32) -> Made;
    l2_clip(a: BufferId, eps: f32, scale: f32, cap: f32) -> Made;
    softmax_rows(x: BufferId, mask: BufferId, scale: f32) -> Made;
    softmax_short(x: BufferId, scale: Option<f32>) -> Made;
    sum_products(w: BufferId, x: BufferId) -> Made;
    rms_norm(a: BufferId, gamma: Option<BufferId>, eps: f32) -> Made;
    rms_norm_grouped(
        a: BufferId, gamma: Option<BufferId>, group: usize, stat: Statistic,
    ) -> Made;
    rms_norm_blocks(
        src: BufferId, of: &NormBlocks, gamma: Option<BufferId>,
        eps: f32,
    ) -> Made;
});

noted!(TopKOps {
    pick_normalize(x: BufferId, ids: BufferId, eps: Option<f32>, scale: Option<f32>) -> Made;
    top_k_pick_normalize(
        select: BufferId, source: BufferId, k: usize, eps: Option<f32>, scale: Option<f32>,
    ) -> [Made; 2];
    argmax_row(a: BufferId) -> Made;
    top_k_ids(a: BufferId, k: usize) -> Made;
    top_k_pairs(a: BufferId, of_pairs: bool) -> Made;
    top_k_candidates(a: BufferId) -> Made;
    unselected_positions(
        scores: BufferId, visible: BufferId, choice: tt_kernels::choice_mask::Choice,
    ) -> Made;
    wide_top_k_ids(a: BufferId, limits: BufferId, k: usize) -> Made;
    sort_planes(a: BufferId, spec: tt_kernels::sfpu::sort::Spec) -> SortedBuffers;
});

noted!(MoeOps {
    matmul_routed(
        a: BufferId, b: BufferId, ids: BufferId, of: RoutedProduct, fidelity: Option<Fidelity>,
    ) -> Made;
    matmul_routed_many(
        a: BufferId, bs: &[BufferId], ids: BufferId, of: RoutedProduct, fidelity: Option<Fidelity>,
    ) -> Vec<Made>;
    matmul_grouped(
        a: BufferId, b: BufferId, pid: BufferId, of: GroupedProduct,
        fidelity: Option<Fidelity>,
    ) -> Made;
    matmul_grouped_dense(
        a: BufferId, b: BufferId, pid: BufferId, of: GroupedProduct,
        fidelity: Option<Fidelity>,
    ) -> Made;
    select_dense(slots: BufferId, table: [usize; 2], indices: BufferId) -> Made;
    combine_dense(slots: BufferId, table: [usize; 2], picks: BufferId) -> Made;
    moe_grouped_fused(
        of: GroupedMoe,
        fidelity: Option<Fidelity>,
    ) -> Made;
    hyper_write_norm(
        operands: [BufferId; 4], streams: usize, eps: f32,
    ) -> Vec<Made>;
    sum_norm_add(ids: &[BufferId], eps: [f32; 2], then: Option<Elem>) -> Vec<Made>;
    grouped_filter(ids: &[BufferId], shape: GroupedFilter) -> Made;
    hyper_read_mix(
        m_low: BufferId, w_up: BufferId, xn: BufferId, streams: usize, fidelity: Option<Fidelity>,
    ) -> Made;
    hyper_boundary(of: HyperBoundary, fidelity: Option<Fidelity>) -> Vec<Made>;
    route_pages(ids: BufferId, experts: usize, zeros: Zeros) -> Vec<Made>;
});

impl EngineInfo for NoteEngine {
    fn supports_dram(&self) -> bool {
        true
    }
    fn supports_batched_layout(&self) -> bool {
        self.answers.batched_layout
    }
    fn linked_units(&self) -> usize {
        self.answers.linked_units
    }
    fn math_mode(&self) -> MathMode {
        self.answers.math
    }
}

crate::engine_defaults!(NoteEngine: CaptureOps, ReplayOps, StateOps, ProfileOps, ProbeOps);
