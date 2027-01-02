//! An operation of the card's sends it the same work from `TtBackend` and from `Tt`'s fusion stream.
//!
//! Each public function that is one op on the card (`rope`, `matmul_grouped`, `attention_online`,
//! ..) is called on both backends against an engine that computes nothing and writes down every
//! call it gets, with its arguments: the two lists are equal. An operation the card does not take
//! as it is laid is composed inside the stream, where the eager call leaves that to its caller; it
//! is named as such below.

#![cfg(feature = "fusion")]

use std::any::Any;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use burn_backend::{Backend, DType};
use burn_tensor::{Bool, Int, Tensor, TensorData};
use burn_tt::engine::*;
use burn_tt::{
    attach, with_numerics, AttentionOperands, BlockArg, BlockMove, BoundedAttention, BoundedBias,
    BoundedKeys, BoundedSegment, BufferId, ConvEpilogue, DeltaJobs, DenseRows, Elem, Float,
    GroupedFilter, GroupedMoe, GroupedProduct, HyperBoundary, IndexShape, MatmulArg, NormBlocks,
    NormScale, Numerics, OnlineAttention, PartialsAttention, PartialsOperands, RoutedProduct,
    RowsAttention, Tt, TtBackend, TtDevice, TtError, Update, WindowRows, Zeros,
};
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::sfpu::norm::Statistic;
use tt_kernels::sfpu::reduce::Axis;
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{Block, Eltwise, Routed};

type Made = Result<(BufferId, [usize; 2]), TtError>;

/// Computes nothing: every buffer is its dims, and every call a line of `calls`.
#[derive(Default)]
struct Recorder {
    calls: Arc<Mutex<Vec<String>>>,
    last: BufferId,
    dims: HashMap<BufferId, [usize; 2]>,
}

impl Recorder {
    fn note(&mut self, name: &str, args: impl Debug) {
        self.calls.lock().unwrap().push(format!("{name} {args:?}"));
    }

    /// The call `name` that makes a buffer of `dims`.
    fn make(&mut self, name: &str, args: impl Debug, dims: [usize; 2]) -> (BufferId, [usize; 2]) {
        self.note(name, args);
        self.last = self.last.next();
        self.dims.insert(self.last, dims);
        (self.last, dims)
    }

    fn makes(
        &mut self,
        name: &str,
        args: impl Debug,
        dims: &[[usize; 2]],
    ) -> Vec<(BufferId, [usize; 2])> {
        self.note(name, args);
        dims.iter().map(|&d| self.make("  ->", d, d)).collect()
    }
}

type Made2 = Result<Vec<(BufferId, [usize; 2])>, TtError>;

/// The slots' dims of a `[rows, n]` product laid dense.
fn dense(rows: usize, n: usize) -> [usize; 2] {
    [rows * 32, n.div_ceil(32).div_ceil(32) * 32]
}

impl StagedOps for Recorder {
    fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
        Err(TtError::Device("a product staged through the host".into()))
    }
}

impl EngineInfo for Recorder {
    fn linked_units(&self) -> usize {
        64
    }

    fn supports_dram(&self) -> bool {
        true
    }

    fn supports_batched_layout(&self) -> bool {
        true
    }
}

impl BufferOps for Recorder {
    fn free(&mut self, id: BufferId) {
        self.note("free", id);
    }

    fn upload(&mut self, v: &[f32], r: usize, c: usize) -> Result<BufferId, TtError> {
        Ok(self.make("upload", (v.first(), r, c), [r, c]).0)
    }

    fn upload_bf16(&mut self, v: &[u16], r: usize, c: usize) -> Result<BufferId, TtError> {
        Ok(self.make("upload_bf16", (v.first(), r, c), [r, c]).0)
    }

    fn upload_bits(
        &mut self,
        v: &[u32],
        r: usize,
        c: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        Ok(self.make("upload_bits", (v.first(), r, c, elem), [r, c]).0)
    }

    fn metadata(&mut self, v: &[u32], dims: [usize; 2], elem: Elem) -> Result<BufferId, TtError> {
        Ok(self.make("metadata", (v, dims, elem), dims).0)
    }

    fn zeros_dram(&mut self, dims: [usize; 2], elem: Elem) -> Made {
        Ok(self.make("zeros_dram", (dims, elem), dims))
    }

    fn cast_float(&mut self, a: BufferId, to: Float) -> Made {
        Ok(self.make("cast_float", (a, to), self.dims[&a]))
    }

    fn cast_block(&mut self, a: BlockArg, to: Float) -> Made {
        Ok(self.make("cast_block", (a, to), a.dims))
    }
}

impl PlacementOps for Recorder {
    fn cast_bfp(&mut self, a: BufferId, format: Option<BfpFormat>) -> Made {
        Ok(self.make("cast_bfp", (a, format), self.dims[&a]))
    }
}

impl RowOps for Recorder {
    fn copy_blocks(&mut self, a: BufferId, moves: &[BlockMove], dims: [usize; 2]) -> Made {
        Ok(self.make("copy_blocks", (a, moves, dims), dims))
    }

    fn repack(&mut self, a: BufferId, sources: &[[usize; 2]], dims: [usize; 2]) -> Made {
        Ok(self.make("repack", (a, sources.len(), dims), dims))
    }

    fn repack_many(
        &mut self,
        a: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Made {
        Ok(self.make("repack_many", (a, sources.len(), dims), dims))
    }

    fn gather_rows(&mut self, a: &[BufferId], rows: &[(usize, usize)], cols: usize) -> Made {
        Ok(self.make("gather_rows", (a, rows, cols), [rows.len(), cols]))
    }

    fn select_rows(&mut self, table: BufferId, ids: BufferId, block: usize) -> Made {
        let [r, c] = self.dims[&ids];
        let dims = [r * c * block, self.dims[&table][1]];
        Ok(self.make("select_rows", (table, ids, block), dims))
    }

    fn slice_rows(&mut self, a: BufferId, first: usize, rows: usize) -> Made {
        let dims = [rows, self.dims[&a][1]];
        Ok(self.make("slice_rows", (a, first, rows), dims))
    }

    fn read_view(&mut self, a: BufferId, first: usize, rows: usize, cols: usize) -> Made {
        Ok(self.make("read_view", (a, first, rows, cols), [rows, cols]))
    }

    fn split_row(&mut self, a: BufferId, s: tt_kernels::tensor::RowSplit) -> Made {
        Ok(self.make("split_row", (a, s), [s.rows, s.w]))
    }

    fn fold_row(&mut self, a: BufferId, dims: [usize; 2], fill: u32) -> Made {
        Ok(self.make("fold_row", (a, dims, fill), dims))
    }
}

impl RowWriteOps for Recorder {
    fn scatter_rows(&mut self, t: BufferId, ids: BufferId, v: BufferId, at: IndexShape) -> Made {
        Ok(self.make("scatter_rows", (t, ids, v, at), self.dims[&t]))
    }

    fn scatter_rows_into(
        &mut self,
        t: BufferId,
        ids: BufferId,
        v: BlockArg,
        at: IndexShape,
        repeats: tt_kernels::index::Repeats,
    ) -> Result<(), TtError> {
        self.note("scatter_rows_into", (t, ids, v, at, repeats));
        Ok(())
    }
}

impl EltwiseOps for Recorder {
    fn eltwise(&mut self, kind: SfpuOp, scalar: f32, a: BufferId, b: Option<BufferId>) -> Made {
        Ok(self.make("eltwise", (kind, scalar, a, b), self.dims[&a]))
    }

    fn eltwise_op(
        &mut self,
        op: Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Made {
        Ok(self.make("eltwise_op", (op, a, b, c), self.dims[&a]))
    }

    fn eltwise_blocks(
        &mut self,
        op: Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Made {
        Ok(self.make("eltwise_blocks", (op, a, b, c), a.dims))
    }

    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        out: Float,
    ) -> Made {
        Ok(self.make("rope_blocks", (x, cos, sin, head, out), x.dims))
    }
}

impl ReduceOps for Recorder {
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Made {
        let [r, c] = self.dims[&a];
        let dims = match axis {
            Axis::Rows => [1, c],
            Axis::Cols => [r, 1],
        };
        Ok(self.make("reduce", (a, op, axis, then, reorder), dims))
    }

    fn sum_products(&mut self, w: BufferId, x: BufferId) -> Made {
        let ([_, cols], [_, n]) = (self.dims[&w], self.dims[&x]);
        let rows = if n == 1 { 1 } else { 32 * n };
        Ok(self.make("sum_products", (w, x), [rows, cols]))
    }

    fn softmax_rows(&mut self, x: BufferId, mask: BufferId, scale: f32) -> Made {
        Ok(self.make("softmax_rows", (x, mask, scale), self.dims[&x]))
    }

    fn softmax_short(&mut self, x: BufferId, scale: Option<f32>) -> Made {
        Ok(self.make("softmax_short", (x, scale), self.dims[&x]))
    }

    fn rms(&mut self, a: BufferId, eps: f32) -> Made {
        Ok(self.make("rms", (a, eps), [self.dims[&a][0], 1]))
    }

    fn rms_norm(&mut self, a: BufferId, gamma: Option<BufferId>, eps: f32) -> Made {
        Ok(self.make("rms_norm", (a, gamma, eps), self.dims[&a]))
    }

    fn rms_norm_grouped(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        stat: Statistic,
    ) -> Made {
        let args = (a, gamma, group, stat);
        Ok(self.make("rms_norm_grouped", args, self.dims[&a]))
    }

    fn rms_norm_blocks(
        &mut self,
        src: BufferId,
        of: &NormBlocks,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Made {
        let dims = [of.rows, of.at.len() * of.width];
        Ok(self.make("rms_norm_blocks", (src, of, gamma, eps), dims))
    }
}

impl MatmulOps for Recorder {
    fn matmul_dram(&mut self, a: MatmulArg, b: MatmulArg) -> Made {
        let ([ar, ac], [br, bc]) = (self.dims[&a.id], self.dims[&b.id]);
        let dims = [
            if a.transposed { ac } else { ar },
            if b.transposed { br } else { bc },
        ];
        Ok(self.make("matmul_dram", (a, b), dims))
    }

    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Made {
        let dims = [items.len() * mkn[0], mkn[2]];
        Ok(self.make("matmul_dram_batched", (a, b, items, mkn), dims))
    }

    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: tt_kernels::session::BatchedLayout,
    ) -> Made {
        let rows = match layout.stacked || items.len() == 1 {
            true => mkn[0],
            false => mkn[0].div_ceil(32) * 32,
        };
        let dims = [items.len() * rows, mkn[2]];
        Ok(self.make(
            "matmul_dram_batched_layout",
            (a, b, items, mkn, layout),
            dims,
        ))
    }
}

impl AttentionOps for Recorder {
    fn delta_rule(
        &mut self,
        x: [BufferId; 6],
        update: Update,
        jobs: &DeltaJobs<tt_kernels::delta_rule::Item>,
    ) -> Made2 {
        let made = [jobs.out, self.dims[&x[0]]];
        Ok(self.makes("delta_rule", (x, update, jobs), &made))
    }

    fn delta_blocks(
        &mut self,
        x: [BufferId; 8],
        update: Update,
        jobs: &DeltaJobs<tt_kernels::delta_blocks::Item>,
    ) -> Made2 {
        let made = [jobs.out, self.dims[&x[0]]];
        Ok(self.makes("delta_blocks", (x, update, jobs), &made))
    }

    fn delta_blocks_raw(&mut self, x: [BufferId; 6], update: Update, dims: [usize; 4]) -> Made2 {
        let made = [self.dims[&x[3]], self.dims[&x[0]]];
        Ok(self.makes("delta_blocks_raw", (x, update, dims), &made))
    }

    fn attention_rows(
        &mut self,
        of: AttentionOperands,
        sinks: Option<[BufferId; 2]>,
        asked: &RowsAttention,
    ) -> Made {
        Ok(self.make("attention_rows", (of, sinks, asked), asked.place.out))
    }

    fn attention_online(&mut self, of: AttentionOperands, asked: &OnlineAttention) -> Made {
        let out = [asked.rows, asked.dims[2]];
        Ok(self.make("attention_online", (of, asked), out))
    }

    fn attention_bounded(
        &mut self,
        q: BufferId,
        segments: &[BoundedSegment],
        asked: &BoundedAttention,
    ) -> Made {
        Ok(self.make("attention_bounded", (q, segments, asked), asked.out))
    }

    fn attention_partials(&mut self, of: PartialsOperands, asked: &PartialsAttention) -> Made {
        // A tile column for the maxima and one for the sums beside the outputs'.
        let out = [asked.rows, asked.dims[3].div_ceil(32) * 32 + 64];
        Ok(self.make("attention_partials", (of, asked), out))
    }
}

impl CacheOps for Recorder {
    fn attention_chosen(
        &mut self,
        x: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
    ) -> Made {
        let dims = [shape.kv * shape.per * t, shape.d];
        Ok(self.make("attention_chosen", (x, shape, t), dims))
    }

    fn write_blocks(
        &mut self,
        x: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        update: Update,
    ) -> Made {
        Ok(self.make("write_blocks", (x, heads, d, update), self.dims[&x[0]]))
    }

    fn take_blocks(&mut self, cache: BufferId, ids: BufferId, d: usize) -> Made {
        let ([_, c], [r, n]) = (self.dims[&cache], self.dims[&ids]);
        let dims = [c / 32 * r * n * (1024 / d), d];
        Ok(self.make("take_blocks", (cache, ids, d), dims))
    }

    fn causal_conv(
        &mut self,
        [x, state, taps]: [BufferId; 3],
        cols: Option<tt_kernels::causal_conv::Cols>,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Made {
        let dims = [self.dims[&x][0], self.dims[&state][1]];
        let args = (x, cols, state, taps, dilation, epilogue);
        Ok(self.make("causal_conv", args, dims))
    }

    fn conv_carry(
        &mut self,
        [x, state, index]: [BufferId; 3],
        cols: Option<tt_kernels::causal_conv::Cols>,
    ) -> Made {
        Ok(self.make("conv_carry", (x, cols, state, index), self.dims[&state]))
    }
}

impl TopKOps for Recorder {
    fn top_k_pick_normalize(
        &mut self,
        s: BufferId,
        x: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        let dims = [self.dims[&s][0], k];
        let args = (s, x, k, eps, scale);
        let made = self.makes("top_k_pick_normalize", args, &[dims; 2]);
        Ok([made[0], made[1]])
    }

    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Made {
        Ok(self.make("top_k_ids", (a, k), [self.dims[&a][0], k]))
    }

    fn top_k_pairs(&mut self, a: BufferId, of_pairs: bool) -> Made {
        Ok(self.make("top_k_pairs", (a, of_pairs), [self.dims[&a][0], 32]))
    }

    fn top_k_candidates(&mut self, a: BufferId) -> Made {
        let [rows, cols] = self.dims[&a];
        let runs = tt_kernels::sfpu::candidates::runs(
            cols.div_ceil(32),
            tt_kernels::tensor::TOP_K_RUN_MAX,
        );
        Ok(self.make("top_k_candidates", a, [rows, 64 * runs]))
    }

    fn unselected_positions(
        &mut self,
        scores: BufferId,
        visible: BufferId,
        choice: tt_kernels::choice_mask::Choice,
    ) -> Made {
        let [rows, cols] = self.dims[&scores];
        let dims = [rows, cols * choice.block];
        Ok(self.make("unselected_positions", (scores, visible, choice), dims))
    }

    fn wide_top_k_ids(&mut self, a: BufferId, limits: BufferId, k: usize) -> Made {
        Ok(self.make("wide_top_k_ids", (a, limits, k), [self.dims[&a][0], k]))
    }
}

impl MoeOps for Recorder {
    fn matmul_routed(
        &mut self,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        of: RoutedProduct,
        fidelity: Option<Fidelity>,
    ) -> Made {
        let dims = [self.dims[&a][0], of.cols(|| self.dims[&b][1])];
        Ok(self.make("matmul_routed", (a, b, ids, of, fidelity), dims))
    }

    fn matmul_routed_many(
        &mut self,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        of: RoutedProduct,
        fidelity: Option<Fidelity>,
    ) -> Made2 {
        let n = of.cols(|| self.dims[&bs[0]][1]);
        let dims = vec![[self.dims[&a][0], n]; bs.len()];
        Ok(self.makes("matmul_routed_many", (a, bs, ids, of, fidelity), &dims))
    }

    fn matmul_grouped(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        of: GroupedProduct,
        fidelity: Option<Fidelity>,
    ) -> Made {
        let dims = [self.dims[&a][0], of.cols(|| self.dims[&b][1])];
        Ok(self.make("matmul_grouped", (a, b, pid, of, fidelity), dims))
    }

    fn matmul_grouped_dense(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        of: GroupedProduct,
        fidelity: Option<Fidelity>,
    ) -> Made {
        let n = of.cols(|| self.dims[&b][1]);
        let dims = dense(self.dims[&a][0], n);
        Ok(self.make("matmul_grouped_dense", (a, b, pid, of, fidelity), dims))
    }

    fn select_dense(&mut self, slots: BufferId, table: [usize; 2], ids: BufferId) -> Made {
        let dims = [self.dims[&ids][1], table[1]];
        Ok(self.make("select_dense", (slots, table, ids), dims))
    }

    fn combine_dense(&mut self, slots: BufferId, table: [usize; 2], picks: BufferId) -> Made {
        let dims = [self.dims[&picks][0], table[1]];
        Ok(self.make("combine_dense", (slots, table, picks), dims))
    }

    fn moe_grouped_fused(&mut self, of: GroupedMoe, fidelity: Option<Fidelity>) -> Made {
        let dims = dense(self.dims[&of.page_rows][1], self.dims[&of.x][1]);
        Ok(self.make("moe_grouped_fused", (of, fidelity), dims))
    }

    fn hyper_write_norm(&mut self, of: [BufferId; 4], streams: usize, eps: f32) -> Made2 {
        let dims = [self.dims[&of[0]]; 2];
        Ok(self.makes("hyper_write_norm", (of, streams, eps), &dims))
    }

    fn hyper_read_mix(
        &mut self,
        m: BufferId,
        w: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Option<Fidelity>,
    ) -> Made {
        let dims = [self.dims[&m][0], self.dims[&xn][1] / streams];
        Ok(self.make("hyper_read_mix", (m, w, xn, streams, fidelity), dims))
    }

    fn hyper_boundary(&mut self, of: HyperBoundary, fidelity: Option<Fidelity>) -> Made2 {
        let dims = [of.x, of.y, of.w].map(|id| self.dims[&id]);
        Ok(self.makes("hyper_boundary", (of, fidelity), &dims))
    }

    fn sum_norm_add(&mut self, ids: &[BufferId], eps: [f32; 2], then: Option<Elem>) -> Made2 {
        let dims = vec![self.dims[&ids[2]]; 1 + usize::from(then.is_some())];
        Ok(self.makes("sum_norm_add", (ids, eps, then), &dims))
    }

    fn grouped_filter(&mut self, ids: &[BufferId], shape: GroupedFilter) -> Made {
        let dims = self.dims[ids.last().expect("a part")];
        Ok(self.make("grouped_filter", (ids, shape), dims))
    }

    fn route_pages(&mut self, ids: BufferId, experts: usize, zeros: Zeros) -> Made2 {
        let picks @ [t, k] = self.dims[&ids];
        let pages = (t * k).div_ceil(32) + experts;
        let dims = [[pages, 1], [1, 32 * pages], [1, 32 * pages], picks];
        Ok(self.makes("route_pages", (ids, experts, zeros), &dims))
    }
}

burn_tt::engine_defaults!(Recorder: CaptureOps, ProbeOps, ProfileOps, ReplayOps, RoundedOps, StateOps);

/// A float tensor whose first value tells it from the case's others.
fn real<B: Backend<Device = TtDevice>, const D: usize>(
    first: f32,
    dims: [usize; D],
    dtype: DType,
    device: &TtDevice,
) -> Tensor<B, D> {
    let mut values = vec![0.5; dims.iter().product()];
    values[0] = first;
    let data = TensorData::new(values, dims).convert_dtype(dtype);
    Tensor::from_data(data, (device, dtype))
}

fn whole<B: Backend<Device = TtDevice>, const D: usize>(
    dims: [usize; D],
    device: &TtDevice,
) -> Tensor<B, D, Int> {
    let values = vec![0i32; dims.iter().product()];
    Tensor::from_data(TensorData::new(values, dims), (device, DType::I32))
}

fn flags<B: Backend<Device = TtDevice>, const D: usize>(
    dims: [usize; D],
    device: &TtDevice,
) -> Tensor<B, D, Bool> {
    let values = vec![false; dims.iter().product()];
    Tensor::from_data(TensorData::new(values, dims), device)
}

/// What a call made, kept until the device has run it; `None` where the call left it to its caller.
type Kept = Option<Box<dyn Any>>;

fn kept<T: 'static>(made: Option<T>) -> Kept {
    made.map(|t| Box::new(t) as Box<dyn Any>)
}

/// An operation by name, and one call of it.
type Case = (&'static str, fn(&TtDevice) -> Kept);

/// Every operation, called on `B`.
fn cases<B: Backend<Device = TtDevice>>() -> Vec<Case> {
    const F: DType = DType::F32;
    const H: DType = DType::BF16;
    fn slots<B: Backend<Device = TtDevice>>(d: &TtDevice) -> DenseRows<B> {
        let (a, b) = (real(1.0, [64, 64], F, d), real(2.0, [64, 128], F, d));
        burn_tt::matmul_grouped_dense(&a, &b, &whole([2, 1], d), 2, Routed::Columns, Some(1))
            .expect("the product's dense rows")
    }
    vec![
        ("write_block_cache", |d| {
            let (c, n) = (
                real::<B, 4>(1.0, [1, 1, 128, 64], H, d),
                real(2.0, [1, 2, 3, 64], H, d),
            );
            kept(Some(burn_tt::write_block_cache(c, &whole([3, 1], d), n)))
        }),
        ("take_blocks", |d| {
            let c = real::<B, 4>(1.0, [1, 1, 128, 64], H, d);
            kept(Some(burn_tt::take_blocks(c, &whole([4], d), 64)))
        }),
        ("take_blocks, part of a tile", |d| {
            let c = real::<B, 4>(1.0, [1, 1, 128, 64], H, d);
            kept(Some(burn_tt::take_blocks(c, &whole([1], d), 64)))
        }),
        ("attention_chosen", |d| {
            let c = |x| real::<B, 4>(x, [1, 1, 128, 64], H, d);
            let q = real::<B, 4>(1.0, [1, 2, 64, 64], F, d);
            let (ids, skip) = (whole([32, 2], d), flags([32, 32], d));
            kept(Some(burn_tt::attention_chosen(
                q,
                [c(2.0), c(3.0)],
                &ids,
                &skip,
                0.125,
            )))
        }),
        ("attention_chosen, under the reference contract", |d| {
            let c = |x| real::<B, 4>(x, [1, 1, 128, 64], H, d);
            let q = real::<B, 4>(1.0, [1, 2, 64, 64], F, d);
            let (ids, skip) = (whole([32, 2], d), flags([32, 32], d));
            with_numerics(Numerics::Reference, || {
                kept(Some(burn_tt::attention_chosen(
                    q,
                    [c(2.0), c(3.0)],
                    &ids,
                    &skip,
                    0.125,
                )))
            })
        }),
        ("write_rows", |d| {
            let (t, v) = (real::<B, 2>(1.0, [64, 32], F, d), real(2.0, [3, 32], F, d));
            kept(Some(burn_tt::write_rows(t, &whole([3, 1], d), v)))
        }),
        ("wide_top_k_ids", |d| {
            let x = real::<B, 2>(1.0, [2, 256], F, d);
            kept(burn_tt::wide_top_k_ids(&x, &whole([2, 1], d), 40))
        }),
        ("top_k_pairs", |d| {
            kept(burn_tt::top_k_pairs(&real::<B, 2>(1.0, [2, 256], F, d)))
        }),
        ("top_k_of_pairs", |d| {
            kept(burn_tt::top_k_of_pairs(&real::<B, 2>(1.0, [2, 64], F, d)))
        }),
        ("top_k_candidates", |d| {
            kept(burn_tt::top_k_candidates(&real::<B, 2>(
                1.0,
                [2, 256],
                F,
                d,
            )))
        }),
        ("select_blocks", |d| {
            let t = real::<B, 2>(1.0, [64, 32], H, d);
            kept(burn_tt::select_blocks(&t, &whole([3], d), 4))
        }),
        ("select_blocks of a block-float table", |d| {
            let (x, w) = (real::<B, 2>(1.0, [64, 64], F, d), real(2.0, [64, 32], F, d));
            let t = burn_tt::matmul_stored(&x, &w, BfpFormat::Bfp8).expect("a product");
            kept(burn_tt::select_blocks(&t, &whole([3], d), 4))
        }),
        ("attention_bounded", |d| {
            let q = real::<B, 4>(1.0, [1, 2, 32, 64], F, d);
            let keys = |x, bias| BoundedKeys {
                k: real(x, [1, 1, 64, 64], H, d),
                v: real(x + 1.0, [1, 1, 64, 64], H, d),
                bias,
            };
            let shared = BoundedBias::Shared(real(8.0, [64, 1], H, d));
            let segments = [keys(2.0, Some(shared)), keys(4.0, None)];
            kept(burn_tt::attention_bounded(&q, &segments, 1.0))
        }),
        ("attention_bounded of ragged rows", |d| {
            let q = real::<B, 4>(1.0, [1, 2, 20, 64], F, d);
            let segments = [BoundedKeys {
                k: real(2.0, [1, 1, 64, 64], H, d),
                v: real(3.0, [1, 1, 64, 64], H, d),
                bias: Some(BoundedBias::Position(real(4.0, [64, 20], H, d))),
            }];
            kept(burn_tt::attention_bounded(&q, &segments, 1.0))
        }),
        ("delta_rule", |d| {
            let r = |x, s| real::<B, 4>(x, s, F, d);
            let w = |x| real::<B, 3>(x, [1, 2, 4], F, d);
            let (s, v) = (r(1.0, [1, 4, 32, 32]), r(4.0, [1, 2, 4, 32]));
            let (q, k) = (r(2.0, [1, 2, 2, 32]), r(3.0, [1, 2, 2, 32]));
            kept(burn_tt::delta_rule(&s, &q, &k, &v, &w(5.0), &w(6.0)))
        }),
        ("delta_wy", |d| {
            let r = |x, rows, cols| real::<B, 4>(x, [1, 2, rows, cols], F, d);
            kept(burn_tt::delta_wy(
                &r(1.0, 128, 128),
                &burn_tt::DeltaWy {
                    a: r(2.0, 64, 32),
                    rw: r(3.0, 64, 128),
                    ru: r(4.0, 64, 128),
                    qg: r(5.0, 64, 128),
                    p: r(6.0, 64, 32),
                    kdt: r(7.0, 256, 32),
                    gamma: r(8.0, 64, 1),
                },
            ))
        }),
        ("delta_wy_raw", |d| {
            let r = |x, c| real::<B, 3>(x, [1, 40, c], F, d);
            let s = real::<B, 4>(1.0, [1, 4, 128, 128], F, d);
            let (q, k, v) = (r(2.0, 256), r(3.0, 256), r(4.0, 512));
            kept(burn_tt::delta_wy_raw(
                &s,
                &q,
                &k,
                &v,
                &r(5.0, 4),
                &r(6.0, 4),
            ))
        }),
        ("delta_wy_raw_from", |d| {
            let r = |x, c| real::<B, 3>(x, [1, 40, c], F, d);
            let s = real::<B, 4>(1.0, [1, 4, 128, 128], F, d);
            let (q, k, v) = (r(2.0, 256), r(3.0, 256), r(4.0, 512));
            kept(burn_tt::delta_wy_raw_from(
                &s,
                &q,
                &k,
                &v,
                &r(5.0, 4),
                &r(6.0, 4),
            ))
        }),
        ("sum_cards", |d| {
            kept(burn_tt::sum_cards(&real::<B, 2>(1.0, [32, 64], F, d)))
        }),
        ("route_pages", |d| {
            kept(burn_tt::route_pages::<B>(
                &whole([40, 2], d),
                4,
                Zeros::None,
                1,
            ))
        }),
        ("matmul_grouped", |d| {
            let (a, b) = (
                real::<B, 2>(1.0, [64, 64], F, d),
                real(2.0, [64, 128], F, d),
            );
            let pid = whole([2, 1], d);
            kept(burn_tt::matmul_grouped(
                &a,
                &b,
                &pid,
                2,
                Routed::Columns,
                None,
            ))
        }),
        ("matmul_grouped_dense", |d| kept(Some(slots::<B>(d)))),
        ("select_dense", |d| {
            kept(burn_tt::select_dense(&slots::<B>(d), &whole([5], d)))
        }),
        ("combine_dense", |d| {
            kept(burn_tt::combine_dense(&slots::<B>(d), &whole([7, 2], d)))
        }),
        ("moe_grouped_fused", |d| {
            let r = |x, dims| real::<B, 2>(x, dims, F, d);
            let (ids, rows) = (whole([2, 1], d), whole([64], d));
            let pages = burn_tt::Pages {
                picks: rows.clone(),
                slots: ids.clone(),
                ids,
                rows,
                unused: None,
            };
            kept(burn_tt::moe_grouped_fused(
                &r(1.0, [40, 64]),
                &pages,
                &r(2.0, [64, 1]),
                [&r(3.0, [64, 128]), &r(4.0, [64, 128]), &r(5.0, [128, 64])],
                2,
                Some(2),
            ))
        }),
        ("hyper_write_norm", |d| {
            let r = |x, c| real::<B, 3>(x, [1, 37, c], F, d);
            let scale = real::<B, 1>(4.0, [128], F, d);
            kept(burn_tt::hyper_write_norm(
                &r(1.0, 128),
                &r(2.0, 64),
                &r(3.0, 2),
                &scale,
                2,
                1e-6,
            ))
        }),
        ("hyper_read_mix", |d| {
            let r = |x, c| real::<B, 3>(x, [1, 37, c], F, d);
            let w = real::<B, 2>(2.0, [64, 128], F, d);
            kept(burn_tt::hyper_read_mix(&r(1.0, 64), &w, &r(3.0, 128), 2))
        }),
        ("hyper_boundary", |d| {
            let r = |x, c| real::<B, 3>(x, [1, 3, c], F, d);
            let weight = |x, dims| real::<B, 2>(x, dims, F, d);
            let read = burn_tt::HyperRead {
                scale: &real(4.0, [128], F, d),
                eps: 1e-6,
                down: &weight(5.0, [128, 32]),
                up: &weight(6.0, [32, 128]),
                inject: &weight(7.0, [128, 2]),
            };
            burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
                kept(burn_tt::hyper_boundary(
                    &r(1.0, 128),
                    &r(2.0, 64),
                    &r(3.0, 2),
                    read,
                ))
            })
        }),
        ("rms_norm of one row", |d| {
            let x = real::<B, 3>(1.0, [1, 1, 128], F, d);
            kept(burn_tt::rms_norm(&x, &real(2.0, [128], F, d), 1e-6))
        }),
        ("rms_norm of rows", |d| {
            let x = real::<B, 3>(1.0, [1, 40, 128], F, d);
            kept(burn_tt::rms_norm(&x, &real(2.0, [128], F, d), 1e-6))
        }),
        ("rms_norm in BF16", |d| {
            let x = real::<B, 3>(1.0, [1, 40, 128], H, d);
            kept(burn_tt::rms_norm(&x, &real(2.0, [128], H, d), 1e-6))
        }),
        ("rms_norm_as", |d| {
            let x = real::<B, 3>(1.0, [1, 40, 128], F, d);
            kept(burn_tt::rms_norm_as(&x, &real(2.0, [128], F, d), 1e-6, H))
        }),
        ("rms_norm_grouped", |d| {
            let x = real::<B, 3>(1.0, [1, 40, 128], F, d);
            kept(burn_tt::rms_norm_grouped(
                &x,
                &real(2.0, [128], F, d),
                64,
                1e-6,
            ))
        }),
        ("rms_norm_grouped_by_reciprocal", |d| {
            let x = real::<B, 3>(1.0, [1, 1, 128], F, d);
            kept(burn_tt::rms_norm_grouped_by_reciprocal(
                &x,
                &real(2.0, [128], F, d),
                64,
                1e-6,
            ))
        }),
        ("rms_norm_heads", |d| {
            let x = real::<B, 4>(1.0, [1, 2, 32, 64], F, d).swap_dims(1, 2);
            kept(burn_tt::rms_norm_heads(&x, &real(2.0, [64], F, d), 1e-6))
        }),
        ("rope", |d| {
            let x = real::<B, 4>(1.0, [1, 2, 32, 64], F, d);
            let t = |x| real::<B, 4>(x, [1, 1, 32, 64], F, d);
            kept(burn_tt::rope(&x, &t(2.0), &t(3.0)))
        }),
        ("rope_as", |d| {
            let x = real::<B, 4>(1.0, [1, 2, 32, 64], F, d);
            let t = |x| real::<B, 4>(x, [1, 1, 32, 64], F, d);
            kept(burn_tt::rope_as(&x, &t(2.0), &t(3.0), H))
        }),
        ("rope of heads of half tiles", |d| {
            let x = real::<B, 4>(1.0, [1, 2, 32, 32], F, d);
            let t = |x| real::<B, 4>(x, [1, 1, 32, 32], F, d);
            kept(burn_tt::rope_as(&x, &t(2.0), &t(3.0), H))
        }),
        ("silu_mul_as", |d| {
            let r = |x| real::<B, 3>(x, [1, 40, 64], F, d);
            with_numerics(Numerics::Reference, || {
                kept(burn_tt::silu_mul_as(&r(1.0), &r(2.0), H))
            })
        }),
        ("matmul_as", |d| {
            let (x, w) = (
                real::<B, 3>(1.0, [1, 40, 64], H, d),
                real(2.0, [64, 96], F, d),
            );
            kept(burn_tt::matmul_as(&x, &w, F))
        }),
        ("matmul_stored", |d| {
            let (x, w) = (
                real::<B, 3>(1.0, [1, 40, 64], F, d),
                real(2.0, [64, 96], F, d),
            );
            kept(burn_tt::matmul_stored(&x, &w, BfpFormat::Bfp8))
        }),
        ("matmul_wide", |d| {
            let (x, w) = (
                real::<B, 3>(1.0, [1, 40, 64], F, d),
                real(2.0, [64, 96], F, d),
            );
            kept(burn_tt::matmul_wide(&x, &w))
        }),
        ("matmul_routed", |d| {
            let (a, b) = (real::<B, 2>(1.0, [2, 64], F, d), real(2.0, [64, 256], F, d));
            let ids = whole([4, 2], d);
            kept(burn_tt::matmul_routed(
                &a,
                &b,
                &ids,
                [1, 2],
                2,
                Routed::Columns,
            ))
        }),
        ("matmul_routed_pair", |d| {
            let b = |x| real::<B, 2>(x, [64, 256], F, d);
            let (a, ids) = (real(1.0, [2, 64], F, d), whole([4, 2], d));
            let (b0, b1) = (b(2.0), b(3.0));
            kept(burn_tt::matmul_routed_pair(
                &a,
                &b0,
                &b1,
                &ids,
                [1, 2],
                2,
                Routed::Columns,
            ))
        }),
        ("top_k_pick_normalize", |d| {
            let r = |x| real::<B, 2>(x, [2, 64], F, d);
            kept(burn_tt::top_k_pick_normalize(
                &r(1.0),
                &r(2.0),
                4,
                Some(1e-6),
                Some(2.0),
            ))
        }),
        ("row_products", |d| {
            let (x, w) = (real::<B, 2>(1.0, [3, 96], F, d), real(2.0, [96, 32], F, d));
            kept(burn_tt::row_products(&x, &w))
        }),
        ("conv_state_shift", |d| {
            let (s, w) = (
                real::<B, 3>(1.0, [1, 3, 64], F, d),
                real(2.0, [1, 5, 64], F, d),
            );
            kept(burn_tt::conv_state_shift(&s, &w, 2))
        }),
        ("causal_conv", |d| {
            let r = |x, rows| real::<B, 3>(x, [1, rows, 64], F, d);
            kept(burn_tt::causal_conv(
                &r(1.0, 40),
                &r(2.0, 3),
                &r(3.0, 4),
                1,
                ConvEpilogue::Silu,
            ))
        }),
        ("causal_conv of columns", |d| {
            let r = |x, rows| real::<B, 3>(x, [1, rows, 64], F, d);
            let x = real::<B, 3>(1.0, [1, 40, 192], F, d).narrow(2, 64, 64);
            kept(burn_tt::causal_conv(
                &x,
                &r(2.0, 3),
                &r(3.0, 4),
                1,
                ConvEpilogue::Silu,
            ))
        }),
        ("window_rows", |d| {
            let r = |x, rows| real::<B, 3>(x, [1, rows, 64], F, d);
            let rows = WindowRows::new(whole::<B, 1>([3], d));
            kept(burn_tt::window_rows(&r(1.0, 3), &r(2.0, 40), &rows))
        }),
        ("attention_sinks", |d| {
            let r = |x, dims| real::<B, 4>(x, dims, F, d);
            let (q, k, v) = (
                r(1.0, [1, 2, 1, 64]),
                r(2.0, [1, 2, 64, 64]),
                r(3.0, [1, 2, 64, 64]),
            );
            let (bias, sink) = (r(4.0, [1, 2, 1, 64]), r(5.0, [1, 2, 1, 1]));
            let mask = flags([1, 1, 1, 64], d);
            kept(burn_tt::attention_sinks(
                &q, &k, &v, &mask, &bias, &sink, 0.125,
            ))
        }),
        ("attention_sinks of heads of half tiles", |d| {
            let r = |x, dims| real::<B, 4>(x, dims, F, d);
            let (q, k, v) = (
                r(1.0, [1, 2, 3, 48]),
                r(2.0, [1, 2, 60, 48]),
                r(3.0, [1, 2, 60, 48]),
            );
            let (bias, sink) = (r(4.0, [1, 2, 3, 60]), r(5.0, [1, 2, 3, 1]));
            let mask = flags([1, 1, 1, 60], d);
            kept(burn_tt::attention_sinks(
                &q, &k, &v, &mask, &bias, &sink, 0.125,
            ))
        }),
        ("attention_partials", |d| {
            let r = |x, dims| real::<B, 4>(x, dims, F, d);
            let (q, k, v) = (
                r(1.0, [1, 2, 32, 64]),
                r(2.0, [1, 2, 64, 64]),
                r(3.0, [1, 2, 64, 64]),
            );
            let (bias, mask) = (r(4.0, [1, 2, 32, 64]), flags([1, 1, 1, 64], d));
            kept(burn_tt::attention_partials(&burn_tt::PartialAttention {
                q,
                k,
                v,
                mask,
                bias,
                blocks: None,
                scale: 0.125,
                lb: 32,
                t: 32,
            }))
        }),
        ("attention_partials of chosen blocks", |d| {
            let r = |x, dims| real::<B, 4>(x, dims, F, d);
            let (q, k, v) = (
                r(1.0, [1, 2, 32, 64]),
                r(2.0, [1, 2, 128, 64]),
                r(3.0, [1, 2, 128, 64]),
            );
            let (bias, mask) = (r(4.0, [1, 2, 32, 64]), flags([1, 1, 1, 64], d));
            kept(burn_tt::attention_partials(&burn_tt::PartialAttention {
                q,
                k,
                v,
                mask,
                bias,
                blocks: Some(whole([1, 2], d)),
                scale: 0.125,
                lb: 32,
                t: 32,
            }))
        }),
        ("attention_partials of short blocks", |d| {
            let r = |x, dims| real::<B, 4>(x, dims, F, d);
            let (q, k, v) = (
                r(1.0, [1, 2, 32, 48]),
                r(2.0, [1, 2, 60, 48]),
                r(3.0, [1, 2, 60, 48]),
            );
            let (bias, mask) = (r(4.0, [1, 2, 32, 60]), flags([1, 1, 1, 60], d));
            kept(burn_tt::attention_partials(&burn_tt::PartialAttention {
                q,
                k,
                v,
                mask,
                bias,
                blocks: None,
                scale: 0.125,
                lb: 20,
                t: 32,
            }))
        }),
        ("attention_online", |d| {
            let r = |x, dims, dtype| real::<B, 4>(x, dims, dtype, d);
            let (q, k) = (r(1.0, [1, 2, 64, 64], F), r(2.0, [1, 2, 128, 64], H));
            let (v, mask) = (r(3.0, [1, 2, 128, 64], H), flags([1, 1, 32, 128], d));
            kept(burn_tt::attention_online(&q, &k, &v, &mask, 0.125, 64, 32))
        }),
        ("attention_online, under the reference contract", |d| {
            let r = |x| real::<B, 4>(x, [1, 2, 64, 64], F, d);
            let mask = flags([1, 1, 32, 64], d);
            with_numerics(Numerics::Reference, || {
                kept(burn_tt::attention_online(
                    &r(1.0),
                    &r(2.0),
                    &r(3.0),
                    &mask,
                    0.125,
                    32,
                    32,
                ))
            })
        }),
        ("top_k_ids", |d| {
            kept(burn_tt::top_k_ids(&real::<B, 2>(1.0, [2, 64], F, d), 5))
        }),
        ("unselected_positions", |d| {
            let x = real::<B, 2>(1.0, [2, 64], F, d);
            kept(burn_tt::unselected_positions(&x, &whole([2, 1], d), 5, 4))
        }),
        ("fold_row", |d| {
            kept(burn_tt::fold_row(
                &real::<B, 2>(1.0, [1, 70], F, d),
                32,
                -1.0,
            ))
        }),
        ("sigmoid", |d| {
            kept(Some(burn_tt::sigmoid(real::<B, 2>(1.0, [2, 64], F, d))))
        }),
        ("grouped_filter", |d| {
            const COLS: usize = 32 * burn_tt::FILTER_GROUP;
            let r = |x| real::<B, 3>(x, [1, 32, COLS], F, d);
            let (projected, f0, f1) = (
                real::<B, 2>(3.0, [32, 64], F, d),
                real::<B, 2>(4.0, [32, COLS], F, d),
                real::<B, 2>(5.0, [32, COLS], F, d),
            );
            let (a, b, z) = (r(1.0), r(2.0), r(6.0));
            let (parts, fixed) = ([&a, &b], [&f0, &f1]);
            kept(burn_tt::grouped_filter(
                &parts,
                &projected,
                [0, 32],
                fixed,
                Some(&z),
                16,
                H,
            ))
        }),
        ("sum_norm_add", |d| {
            let r = |x| real::<B, 3>(x, [1, 40, 128], F, d);
            let s = |x| real::<B, 2>(x, [32, 128], F, d);
            let (a, b, x, g, h) = (r(1.0), r(2.0), r(3.0), s(4.0), s(5.0));
            let (norm, then) = (
                NormScale {
                    scale: &g,
                    eps: 1e-5,
                },
                NormScale {
                    scale: &h,
                    eps: 1e-6,
                },
            );
            kept(burn_tt::sum_norm_add([&a, &b], norm, &x, Some((then, H))))
        }),
    ]
}

/// The calls one operation makes on `B`, and whether it was one of the card's.
fn calls<B: Backend<Device = TtDevice>>(at: u16, op: fn(&TtDevice) -> Kept) -> (Vec<String>, bool) {
    let device = TtDevice::new(at);
    let seen = Arc::<Mutex<Vec<String>>>::default();
    let calls = seen.clone();
    let _guard = attach(device, move |serve| {
        serve.serve(&mut Recorder {
            calls,
            last: BufferId::NONE,
            dims: HashMap::new(),
        });
        Ok(())
    })
    .unwrap();
    let made = with_numerics(Numerics::Performance, || op(&device));
    let failed = B::sync(&device).err();
    let taken = made.is_some();
    drop(made);
    let _ = B::sync(&device);
    let mut seen = std::mem::take(&mut *seen.lock().unwrap());
    seen.extend(failed.map(|e| format!("FAILED {e:?}")));
    (seen, taken)
}

/// Those whose eager call leaves a shape or a contract the card's op does not take to its caller,
/// where the stream, which finds out later, composes it.
const COMPOSED_IN_THE_STREAM: &[&str] = &[
    "select_blocks of a block-float table",
    "attention_bounded of ragged rows",
    "conv_state_shift",
    "attention_sinks of heads of half tiles",
    "attention_partials of short blocks",
    "attention_online, under the reference contract",
];

#[test]
fn both_backends_send_the_card_the_same_work() {
    let eager = cases::<TtBackend>();
    let fused = cases::<Tt>();
    let mut wrong = Vec::new();
    for (i, ((name, e), (_, f))) in eager.into_iter().zip(fused).enumerate() {
        println!("== {name}");
        let (own, taken) = calls::<TtBackend>(20_000 + 2 * i as u16, e);
        own.iter().for_each(|c| println!("eager {c}"));
        println!("eager taken {taken}");
        let (stream, stream_taken) = calls::<Tt>(20_001 + 2 * i as u16, f);
        stream.iter().for_each(|c| println!("fused {c}"));
        println!("fused taken {stream_taken}");
        let ops = |calls: &[String]| -> Vec<String> {
            let ops = calls.iter().filter(|c| !c.starts_with("free"));
            ops.cloned().collect()
        };
        let same = taken && ops(&own) == ops(&stream);
        if same == COMPOSED_IN_THE_STREAM.contains(&name) || !stream_taken {
            wrong.push(name);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}
