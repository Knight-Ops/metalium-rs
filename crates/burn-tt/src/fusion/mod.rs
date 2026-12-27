//! Fusion runtime and backend implementation for Tenstorrent Blackhole.

pub mod chain;
pub(crate) mod custom;
pub mod dag;
pub mod eltwise;

use crate::{TtBackend, TtDevice, TtHandle};
use burn_backend::ops::{ActivationOps, FloatTensorOps};
use burn_backend::tensor::FloatTensor;
use burn_backend::DType;
use burn_fusion::{FusionBackend, FusionRuntime, NumOperations, OperationFuser, Optimization};
use burn_ir::TensorIr;
use chain::{ChainFuser, ChainKind, ChainMatch};
use dag::{DagFuser, DagMatch, DagSrc};
use eltwise::ElementWiseFuser;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Mutex;

/// Fused executions by optimization name (`NumOperations::name`): counted only when the fused
/// path runs, not when a scalar check sends the operations through unfused. `tt_chain_ops`
/// counts the ops an element-wise graph (`tt_chain`) ran as.
static FUSED: Mutex<Option<HashMap<&'static str, usize>>> = Mutex::new(None);

fn count(name: &'static str) {
    *FUSED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry(name)
        .or_default() += 1;
}

/// Number of times the optimization named `name` (`tt_add_relu`, `tt_relu`, `tt_sigmoid`,
/// `tt_silu`, `tt_silu_mul`) has run fused.
pub fn fused_count(name: &str) -> usize {
    FUSED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .and_then(|m| m.get(name).copied())
        .unwrap_or(0)
}

/// Every optimization that has run fused, by name, with its count, sorted by name.
pub fn fused_counts() -> Vec<(&'static str, usize)> {
    let mut all: Vec<_> = FUSED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .map(|m| m.iter().map(|(&n, &c)| (n, c)).collect())
        .unwrap_or_default();
    all.sort();
    all
}

/// Number of times compound `AddRelu` has been executed by the fusion runtime.
pub fn fused_add_relu_count() -> usize {
    fused_count("tt_add_relu")
}

/// Number of times `Relu` has been executed by the fusion runtime.
pub fn fused_relu_count() -> usize {
    fused_count("tt_relu")
}

/// Reset fusion execution counters.
pub fn reset_fusion_counters() {
    *FUSED.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

/// The global tensor for `relative`, read with `relative`'s status. The context's global
/// description carries the status of the id's last use in the whole converted stream, which
/// may be a read after this optimization: taking it would consume a handle still needed.
fn global(context: &burn_fusion::stream::Context<TtHandle>, relative: &TensorIr) -> TensorIr {
    let mut global = context
        .tensors
        .get(&relative.id)
        .cloned()
        .unwrap_or_else(|| relative.clone());
    global.status = relative.status;
    global
}

/// Runs an optimization's operations one by one: its pattern did not hold at execution.
fn run_unfused(
    len: usize,
    context: &mut burn_fusion::stream::Context<TtHandle>,
    execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
) {
    for index in 0..len {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
}

/// Resolve a fused float tensor primitive to an underlying device `TtTensor`.
pub fn resolve_float_tensor(
    tensor: &burn_fusion::FusionTensor<TtFusionRuntime>,
) -> crate::TtTensor {
    let client = burn_fusion::get_client::<TtBackend>(tensor.client.device());
    client.resolve_tensor_float::<TtBackend>(tensor.clone())
}

/// [`resolve_float_tensor`] for an int tensor: a trace's token and position inputs, made under
/// `Tt`, as the device tensors the trace reads.
#[doc(hidden)]
pub fn resolve_int_tensor(tensor: &burn_fusion::FusionTensor<TtFusionRuntime>) -> crate::TtTensor {
    let client = burn_fusion::get_client::<TtBackend>(tensor.client.device());
    client.resolve_tensor_int::<TtBackend>(tensor.clone())
}

/// A device tensor as a `Tt` tensor of this thread's stream: what came from outside the stream (the
/// other card's part of a sum, `crate::mesh_group::all_gather`), for the ops after it to read. The
/// inverse of [`resolve_float_tensor`].
#[doc(hidden)]
pub fn register_float_tensor(
    native: crate::TtTensor,
) -> burn_fusion::FusionTensor<TtFusionRuntime> {
    use burn_backend::TensorMetadata;
    let client = burn_fusion::get_client::<TtBackend>(&native.device);
    let (shape, dtype) = (native.shape(), native.dtype());
    let id = client.register_tensor_handle(crate::TtHandle::Tensor(native));
    burn_fusion::Client::change_client_float::<TtBackend>(
        burn_ir::TensorIr {
            id,
            shape,
            dtype,
            status: burn_ir::TensorStatus::ReadWrite,
        },
        client.clone(),
        client,
        burn_fusion::stream::StreamId::current(),
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TtOptimizationState {
    AddRelu {
        lhs: TensorIr,
        rhs: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    Relu {
        input: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    Chain(ChainMatch),
    Dag(DagMatch),
}

/// A fused pattern. `zeros` are the runtime scalars (relative ids) the match took to be `+0.0`:
/// the fuser sees every scalar as an id whose value is bound only at execution, so
/// [`Optimization::execute`] checks them and runs the original operations when one differs.
#[derive(Debug)]
pub enum TtOptimization {
    AddRelu {
        lhs: TensorIr,
        rhs: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    Relu {
        input: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    /// A [`chain`] pattern.
    Chain(ChainMatch),
    /// A [`dag`] graph of element-wise ops.
    Dag(DagMatch),
}

impl NumOperations for TtOptimization {
    fn len(&self) -> usize {
        match self {
            TtOptimization::AddRelu { num_ops, .. } => *num_ops,
            TtOptimization::Relu { num_ops, .. } => *num_ops,
            TtOptimization::Chain(m) => m.num_ops,
            TtOptimization::Dag(m) => m.num_ops,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            TtOptimization::AddRelu { .. } => "tt_add_relu",
            TtOptimization::Relu { .. } => "tt_relu",
            TtOptimization::Chain(m) => m.kind.name(),
            TtOptimization::Dag(_) => "tt_chain",
        }
    }
}

/// Whether a chain whose scalars held runs as its op: an L2 clip only where its comparison's and
/// its fill's bounds are one value and the fused factor applies to its input (else its
/// operations run as themselves, as the stream would have run them). The input is looked at, not
/// taken.
fn chain_runs(
    m: &ChainMatch,
    bound: &[f64],
    context: &mut burn_fusion::stream::Context<TtHandle>,
) -> bool {
    match m.kind {
        ChainKind::L2Clip => {
            let (cap, fill) = (bound[2], bound[3]);
            let mut x = global(context, &m.inputs[0]);
            x.status = burn_ir::TensorStatus::ReadOnly;
            let x = context.handles.get_float_tensor::<TtBackend>(&x);
            cap.to_bits() == fill.to_bits() && crate::ops::float::l2_clip_applies(&x, cap as f32)
        }
        // Where its knob is on (a plan explored with it on may run after it is turned off); its
        // input, which an operation before the chain may make, is looked at in `execute_chain`.
        ChainKind::Softmax => crate::ops::softmax_short(),
        ChainKind::PickNormalize => crate::ops::pick_normalize(),
        ChainKind::SumProducts => crate::ops::route_joined(),
        _ => true,
    }
}

/// Runs a chain whose scalars held: the operation it composes, on `TtBackend`.
/// `bound`: the values of its bound scalars ([`ChainMatch::bind`]).
fn execute_chain(
    m: &ChainMatch,
    bound: &[f64],
    context: &mut burn_fusion::stream::Context<TtHandle>,
    execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
) {
    for index in 0..m.lead {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
    if matches!(m.kind, ChainKind::Softmax) {
        // The row must take the one op; else the chain's operations as the stream recorded them.
        let mut x = global(context, &m.inputs[0]);
        x.status = burn_ir::TensorStatus::ReadOnly;
        let x = context.handles.get_float_tensor::<TtBackend>(&x);
        if !crate::ops::activation::softmax_short_applies(&x) {
            for index in m.lead..m.num_ops {
                execution
                    .operation_within_optimization(index)
                    .execute(&mut context.handles);
            }
            return;
        }
    }
    if matches!(m.kind, ChainKind::PickNormalize) {
        // Its indices are integers: looked at first, taken only if the one op runs; else the
        // chain's operations as the stream recorded them.
        let peek = |context: &mut burn_fusion::stream::Context<TtHandle>, k: usize| {
            let mut t = global(context, &m.inputs[k]);
            t.status = burn_ir::TensorStatus::ReadOnly;
            t
        };
        let (x, ids) = (peek(context, 0), peek(context, 1));
        let x = context.handles.get_float_tensor::<TtBackend>(&x);
        let ids = context.handles.get_int_tensor::<TtBackend>(&ids);
        // Converted as `float_add_scalar` and `float_mul_scalar` convert them.
        let (eps, scale) = (
            bound.first().map(|&v| v as f32),
            bound.get(1).map(|&v| v as f32),
        );
        let fused = {
            let _op = crate::report::enter(m.kind.name(), true);
            crate::ops::pick_normalize_native(&x, &ids, eps, scale)
        };
        let Some(result) = fused else {
            for index in m.lead..m.num_ops {
                execution
                    .operation_within_optimization(index)
                    .execute(&mut context.handles);
            }
            return;
        };
        count(m.kind.name());
        // Taken as the stream would take them (a last read frees its handle).
        let x = global(context, &m.inputs[0]);
        let _ = context.handles.get_float_tensor::<TtBackend>(&x);
        let ids = global(context, &m.inputs[1]);
        let _ = context.handles.get_int_tensor::<TtBackend>(&ids);
        let out = global(context, &m.out);
        context
            .handles
            .register_float_tensor::<TtBackend>(&out.id, result);
        for &index in &m.drops {
            execution
                .operation_within_optimization(index)
                .execute(&mut context.handles);
        }
        return;
    }
    count(m.kind.name());
    let inputs: Vec<_> = m
        .inputs
        .iter()
        .map(|t| {
            let t = global(context, t);
            context.handles.get_float_tensor::<TtBackend>(&t)
        })
        .collect();
    let result = match m.kind {
        // The generated dispatch: BF16 and block-float inputs widen and round exactly as
        // Burn's composition's casts do.
        ChainKind::Sigmoid => TtBackend::sigmoid(inputs[0].clone()),
        // One SFPU pass where the separate ops would be SFPU ops on plain F32 (the same
        // instructions, so the same bits), else those ops.
        ChainKind::Silu | ChainKind::SiluMul => {
            let x = &inputs[0];
            let y = inputs.get(1);
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::float::float_silu_mul(x, y)
            };
            fused.unwrap_or_else(|| {
                let s = TtBackend::sigmoid(x.clone());
                let t = TtBackend::float_mul(x.clone(), s);
                match y {
                    Some(y) => TtBackend::float_mul(t, y.clone()),
                    None => t,
                }
            })
        }
        // One kernel where the separate ops would be SFPU ops on plain F32 and the row fits a
        // job, else those ops: `eps` converted as `float_add_scalar` converts it.
        // One SFPU pass where the separate ops would be SFPU ops on plain F32, else those ops.
        ChainKind::MulAdd => {
            let first = TtBackend::float_mul(inputs[0].clone(), inputs[1].clone());
            let (c, d) = (&inputs[2], &inputs[3]);
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::float::float_mul_add(c, d, &first)
            };
            fused.unwrap_or_else(|| {
                TtBackend::float_add(first, TtBackend::float_mul(c.clone(), d.clone()))
            })
        }
        // The factor in one op, then the product ([`chain_runs`] has checked it applies).
        ChainKind::L2Clip => {
            let [eps, scale, cap] = [bound[0], bound[1], bound[2]].map(|v| v as f32);
            let _op = crate::report::enter(m.kind.name(), true);
            crate::ops::float::float_l2_clip(&inputs[0], eps, scale, cap)
                .expect("checked by `chain_runs`")
        }
        // One op, bit for bit the five, or the six with the scale (a bound scalar, converted as
        // `float_mul_scalar` converts it); [`chain_runs`] has checked it applies.
        ChainKind::Softmax => {
            let scale = bound.first().map(|&v| v as f32);
            let _op = crate::report::enter(m.kind.name(), true);
            crate::ops::activation::softmax_short_last(&inputs[0], scale)
                .expect("checked by `chain_runs`")
        }
        ChainKind::PickNormalize => unreachable!("run above"),
        // One op where the separate ones would be SFPU ops on plain F32 and the column fits,
        // else those ops.
        ChainKind::SumProducts => {
            let (x, w) = (&inputs[0], &inputs[1]);
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::sum_products_native(x, w)
            };
            fused.unwrap_or_else(|| {
                TtBackend::float_sum_dim(TtBackend::float_mul(x.clone(), w.clone()), 0)
            })
        }
        ChainKind::RmsNorm => {
            let x = &inputs[0];
            let eps = bound[0];
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::float::float_rms_norm(x, eps as f32)
            };
            fused.unwrap_or_else(|| {
                use burn_backend::TensorMetadata;
                let last = x.shape().num_dims() - 1;
                let squares = TtBackend::float_mul(x.clone(), x.clone());
                let mean = TtBackend::float_mean_dim(squares, last);
                let shifted = TtBackend::float_add_scalar(mean, eps.into());
                let rms = TtBackend::float_sqrt(shifted);
                TtBackend::float_div(x.clone(), rms)
            })
        }
    };
    let out = global(context, &m.out);
    context
        .handles
        .register_float_tensor::<TtBackend>(&out.id, result);
    for &index in &m.drops {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
}

/// Runs an element-wise graph ([`dag`]) as the ops [`tt_kernels::sfpu::chain::plan`] cuts it
/// into, where its scalars hold and every operand is plain F32 in `ElementwiseMode::Sfpu` (where
/// each op is bit for bit the ops it stands for); else its operations as themselves.
fn execute_dag(
    m: &DagMatch,
    context: &mut burn_fusion::stream::Context<TtHandle>,
    execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
) {
    use burn_backend::TensorMetadata;
    use tt_kernels::sfpu::chain::{self as sfpu_chain, Src};
    // The ops passed over before the graph run first, as themselves: the graph reads their
    // results.
    for index in 0..m.lead {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
    let unfused = |context: &mut burn_fusion::stream::Context<TtHandle>| {
        for index in m.lead..m.num_ops {
            execution
                .operation_within_optimization(index)
                .execute(&mut context.handles);
        }
    };
    // Each operand's and link's real shape: a link of the split view (`[.., k, w]`) computes the
    // graph's matrix (`[.., k w]`) as it lies.
    let real = |t: &burn_ir::TensorIr| global(context, t).shape.to_vec();
    let input_shapes: Vec<Vec<usize>> = m.inputs.iter().map(real).collect();
    let split = m.split.as_ref().map(|(f, v)| (real(f), real(v)));
    let link_shapes: Vec<Vec<usize>> = m
        .links
        .iter()
        .map(|l| match &split {
            Some((f, v)) if real(&l.out) == *v => f.clone(),
            _ => real(&l.out),
        })
        .collect();
    // Column blocks: the split view `[.., k, w]` of `[.., k w]`, `w` whole tiles, each such
    // operand `[.., k]`. Their tiles a block, else the ops run as themselves.
    let by = match &split {
        Some((f, v)) if !m.blocks.is_empty() => {
            let r = f.len();
            let ok = r >= 1
                && v.len() == r + 1
                && v[..r - 1] == f[..r - 1]
                && v[r - 1] * v[r] == f[r - 1]
                && v[r] % 32 == 0
                && m.blocks.iter().all(|&k| input_shapes[k] == v[..r]);
            if !ok {
                return unfused(context);
            }
            v[r] / 32
        }
        _ => 0,
    };
    let shape_of = |a: DagSrc| match a {
        DagSrc::Input(k) => &input_shapes[k],
        DagSrc::Link(k) => &link_shapes[k],
    };
    let scalars = &context.scalars;
    let graph = m.graph(
        |id| {
            scalars
                .get(&burn_fusion::stream::ScalarId { value: id })
                .copied()
        },
        |j| {
            let s = shape_of(m.links[j].args[0]);
            Some(s[s.len().checked_sub(2)?] as f32)
        },
    );
    let Some(graph) = graph else {
        return unfused(context);
    };
    // Looked at, not taken, until the graph is known to run.
    let peek: Vec<crate::TtTensor> = m
        .inputs
        .iter()
        .map(|t| {
            let mut g = global(context, t);
            g.status = burn_ir::TensorStatus::ReadOnly;
            context.handles.get_float_tensor::<TtBackend>(&g)
        })
        .collect();
    let device = peek[0].device;
    let plain = |t: &crate::TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.device == device
            && crate::tensor::stored_dims(&t.shape().to_vec()).is_some()
    };
    if !(peek.iter().all(plain)
        && crate::server::supports_dram(device)
        && matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Sfpu
        ))
    {
        return unfused(context);
    }
    drop(peek);
    // Every row count a run may be built for: each tensor's rows of a tile.
    let mut rows: Vec<u32> = input_shapes
        .iter()
        .chain(&link_shapes)
        .filter_map(|s| crate::tensor::stored_dims(s))
        .map(|[r, _]| r.min(32) as u32)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    let fits = |kind: u32| {
        let col = sfpu_chain::get(kind).is_some_and(|c| c.inputs() == 2 && c.reduces().is_none());
        rows.iter().all(|&r| {
            let at = tt_kernels::tensor::eltwise_rows(kind, r as usize);
            sfpu_chain::fits(kind, at)
                && (!col || sfpu_chain::fits_as(kind, at, tt_kernels::sfpu::ops::Broadcast::Col))
        })
    };
    let segments = sfpu_chain::plan(&graph, fits);
    let inputs: Vec<crate::TtTensor> = m
        .inputs
        .iter()
        .map(|t| {
            let g = global(context, t);
            context.handles.get_float_tensor::<TtBackend>(&g)
        })
        .collect();
    count("tt_chain");
    let mut values: Vec<Option<crate::TtTensor>> = vec![None; graph.links.len()];
    {
        let _op = crate::report::enter("tt_chain", true);
        for seg in &segments {
            let value = |values: &[Option<crate::TtTensor>], a: Src| match a {
                Src::Input(k) => inputs[k].clone(),
                Src::Link(k) => values[k].clone().expect("an earlier run's result"),
            };
            let out_shape = burn_backend::Shape::from(link_shapes[seg.links.end - 1].clone());
            let args: Vec<crate::TtTensor> = seg.args.iter().map(|&a| value(&values, a)).collect();
            let refs: Vec<&crate::TtTensor> = args.iter().collect();
            let block_at: Vec<usize> = seg
                .args
                .iter()
                .enumerate()
                .filter(|(_, a)| matches!(a, Src::Input(k) if m.blocks.contains(k)))
                .map(|(p, _)| p)
                .collect();
            // The graph's end, rounded to BF16 as it is packed.
            let ends = m.rounded.is_some() && seg.links.end == graph.links.len();
            let to = ends.then_some(DType::BF16);
            let fused = match (seg.links.len(), block_at.as_slice()) {
                (1, _) => None,
                (_, []) => chain_op(seg.kind, &refs, out_shape, to, &fits),
                (_, &[p]) => chain_spread_op(seg.kind, &refs, p, by, out_shape, &fits),
                _ => None,
            };
            match fused {
                Some(out) => {
                    count("tt_chain_ops");
                    values[seg.links.end - 1] = Some(out);
                }
                // The run's links one by one, as the separate ops would run.
                None => {
                    for k in seg.links.clone() {
                        let l = &graph.links[k];
                        let args: Vec<crate::TtTensor> =
                            l.args.iter().map(|&a| value(&values, a)).collect();
                        let refs: Vec<&crate::TtTensor> = args.iter().collect();
                        let block = l
                            .args
                            .iter()
                            .position(|a| matches!(a, Src::Input(i) if m.blocks.contains(i)));
                        values[k] = Some(match (block, &split) {
                            (Some(p), Some((f, v))) => block_link_op(l, &refs, p, f, v),
                            _ => link_op(l, &refs),
                        });
                        count("tt_chain_ops");
                    }
                }
            }
            if ends {
                // Already BF16 where the run rounded it: no cast then.
                let end = values[seg.links.end - 1].take().expect("made above");
                values[seg.links.end - 1] = Some(crate::ops::cast_native(end, DType::BF16));
            }
        }
    }
    for (t, src) in &m.outputs {
        let tensor = match *src {
            DagSrc::Input(k) => inputs[k].clone(),
            DagSrc::Link(k) => values[k].clone().expect("an output ends a run"),
        };
        let g = global(context, t);
        // An alias of another shape (the split view's, a column block's) is the value reshaped.
        let tensor = match burn_backend::TensorMetadata::shape(&tensor) == g.shape {
            true => tensor,
            false => {
                <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(tensor, g.shape.clone())
            }
        };
        context
            .handles
            .register_float_tensor::<TtBackend>(&g.id, tensor);
    }
    for &index in &m.drops {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
}

/// A run of several links as one op on `args` (its result `out`): the same shape, a column as its
/// second operand (its first, the chain's operands swapped), or a row sum's rows
/// ([`crate::ops::float::float_chain_f32`]); `None` where none holds. `to`: the element type asked
/// for, which a run of one shape makes itself; another's result is F32.
fn chain_op(
    kind: u32,
    args: &[&crate::TtTensor],
    out: burn_backend::Shape,
    to: Option<DType>,
    fits: &dyn Fn(u32) -> bool,
) -> Option<crate::TtTensor> {
    use burn_backend::TensorMetadata;
    use tt_kernels::sfpu::chain::{self as sfpu_chain, Chain, Link, Src};
    let same = args.iter().all(|t| t.shape() == args[0].shape());
    if same && out == args[0].shape() {
        let chain = sfpu_chain::get(kind)?;
        if chain.reduces().is_none() {
            return crate::ops::float::float_eltwise_f32_as(kind, [0.0; 2], args, to);
        }
    }
    if let Some(t) = crate::ops::float::float_chain_f32(kind, args, out.clone()) {
        return Some(t);
    }
    // A column first: the chain with its two operands swapped, the column second.
    let chain = sfpu_chain::get(kind)?;
    if args.len() != 2 || chain.reduces().is_some() {
        return None;
    }
    let swap = |a: Src| match a {
        Src::Input(k) => Src::Input(1 - k),
        a => a,
    };
    let links = chain
        .links()
        .iter()
        .map(|l| {
            Link::new(
                l.kind,
                l.scalars(),
                l.args.iter().map(|&a| swap(a)).collect(),
            )
        })
        .collect();
    let swapped = sfpu_chain::intern(Chain::new(2, links).ok()?)?;
    if !fits(swapped) {
        return None;
    }
    crate::ops::float::float_chain_f32(swapped, &[args[1], args[0]], out)
}

/// A run of several links as one op on `args` (its result `out`, the graph's matrix) where
/// `args[p]` is a column-block operand (`[.., k]`, each of its columns a block of `by` tiles of
/// the others' last dimension): `args[p]` spread on the card
/// ([`crate::server::spread_cols`]), then the run's chain with it last
/// ([`crate::server::eltwise_spread`]), bit for bit the run's links over `args[p]` broadcast.
/// `None` where that does not hold: the caller runs the links.
fn chain_spread_op(
    kind: u32,
    args: &[&crate::TtTensor],
    p: usize,
    by: usize,
    out: burn_backend::Shape,
    fits: &dyn Fn(u32) -> bool,
) -> Option<crate::TtTensor> {
    use burn_backend::TensorMetadata;
    use tt_kernels::sfpu::chain::{self as sfpu_chain, Chain, Link, Src};
    let chain = sfpu_chain::get(kind)?;
    let n = args.len();
    if !(2..=3).contains(&n) || chain.inputs() != n || chain.reduces().is_some() || by == 0 {
        return None;
    }
    // The column blocks last: the chain with its operands renumbered.
    let order: Vec<usize> = (0..n).filter(|&k| k != p).chain([p]).collect();
    let kind = match p == n - 1 {
        true => kind,
        false => {
            let to = |k: usize| order.iter().position(|&o| o == k).expect("an operand");
            let links = chain
                .links()
                .iter()
                .map(|l| {
                    let args = l
                        .args
                        .iter()
                        .map(|&a| match a {
                            Src::Input(k) => Src::Input(to(k)),
                            a => a,
                        })
                        .collect();
                    Link::new(l.kind, l.scalars(), args)
                })
                .collect();
            sfpu_chain::intern(Chain::new(n, links).ok()?)?
        }
    };
    if !fits(kind) {
        return None;
    }
    let args: Vec<&crate::TtTensor> = order.iter().map(|&k| args[k]).collect();
    let (whole, blocks) = args.split_at(n - 1);
    let device = whole[0].device;
    let plain = |t: &&crate::TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.device == device
            && t.is_storable()
    };
    let stored = |t: &crate::TtTensor| crate::tensor::stored_dims(&t.shape().to_vec());
    let dims = stored(whole[0])?;
    let w = stored(blocks[0])?;
    let tiles = dims[1] / 32;
    if !args.iter().all(plain)
        || !whole.iter().all(|t| t.shape() == out)
        || dims[1] % 32 != 0
        || tiles != w[1] * by
        || w[0] != dims[0]
        || !crate::server::supports_dram(device)
        || !matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Sfpu
        )
    {
        return None;
    }
    let spread_dims = [dims[0].div_ceil(32) * w[1] * 32, 32];
    let source = crate::ops::plain_dram(blocks[0]);
    let (spread, _) = crate::server::spread_cols(device, source.buffer.id, spread_dims);
    drop(source);
    let drams: Vec<_> = whole.iter().map(|t| crate::ops::plain_dram(t)).collect();
    let ids: Vec<_> = drams.iter().map(|d| d.buffer.id).collect();
    let op = tt_kernels::tensor::Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let (id, got) = match n {
        2 => crate::server::eltwise_spread(device, op, ids[0], Some(spread), None, [by, 0], dims),
        _ => crate::server::eltwise_spread(
            device,
            op,
            ids[0],
            Some(ids[1]),
            Some(spread),
            [0, by],
            dims,
        ),
    };
    drop(drams);
    crate::server::free(device, spread);
    count("tt_chain_blocks");
    Some(crate::ops::device_result_shaped(
        device,
        id,
        got,
        out,
        DType::F32,
    ))
}

/// A column-block link (`args[p]` an operand `[.., k]`) as the ops it stands for: the other
/// operand (the graph's matrix `f`) reshaped to the split view `v`, `args[p]` to `[.., k, 1]`,
/// the backend's broadcast op in the link's operand order, and its result reshaped back.
fn block_link_op(
    l: &tt_kernels::sfpu::chain::Link,
    args: &[&crate::TtTensor],
    p: usize,
    f: &[usize],
    v: &[usize],
) -> crate::TtTensor {
    let ops = |t: crate::TtTensor, s: &[usize]| {
        <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(
            t,
            burn_backend::Shape::from(s.to_vec()),
        )
    };
    let column: Vec<usize> = v[..v.len() - 1].iter().copied().chain([1]).collect();
    let shaped: Vec<crate::TtTensor> = args
        .iter()
        .enumerate()
        .map(|(k, &t)| match k == p {
            true => ops(t.clone(), &column),
            false => ops(t.clone(), v),
        })
        .collect();
    let (a, b) = (shaped[0].clone(), shaped[1].clone());
    let y = match l.kind {
        tt_kernels::kind::ADD => <TtBackend as FloatTensorOps<TtBackend>>::float_add(a, b),
        tt_kernels::kind::SUB => <TtBackend as FloatTensorOps<TtBackend>>::float_sub(a, b),
        tt_kernels::kind::MUL => <TtBackend as FloatTensorOps<TtBackend>>::float_mul(a, b),
        k => panic!("element-wise kind {k:#x} given a column-block operand"),
    };
    ops(y, f)
}

/// One link as the separate op it stands for: a row sum as `sum_dim` over its rows, a broadcast
/// addition, subtraction or product as the backend's op, any other on operands of one shape.
fn link_op(l: &tt_kernels::sfpu::chain::Link, args: &[&crate::TtTensor]) -> crate::TtTensor {
    use burn_backend::TensorMetadata;
    let same = args.iter().all(|t| t.shape() == args[0].shape());
    if l.kind == tt_kernels::sfpu::chain::SUM_ROWS {
        let rank = args[0].shape().num_dims();
        return crate::ops::float::float_sum_dim(args[0].clone(), rank - 2);
    }
    if !same {
        let (a, b) = (args[0].clone(), args[1].clone());
        return match l.kind {
            tt_kernels::kind::ADD => <TtBackend as FloatTensorOps<TtBackend>>::float_add(a, b),
            tt_kernels::kind::SUB => <TtBackend as FloatTensorOps<TtBackend>>::float_sub(a, b),
            tt_kernels::kind::MUL => <TtBackend as FloatTensorOps<TtBackend>>::float_mul(a, b),
            k => panic!("element-wise kind {k:#x} given a broadcast operand"),
        };
    }
    crate::ops::float::float_eltwise_f32(l.kind, l.scalars(), args)
        .unwrap_or_else(|| panic!("element-wise kind {:#x} refused on F32 operands", l.kind))
}

impl Optimization<TtFusionRuntime> for TtOptimization {
    fn execute(
        &mut self,
        context: &mut burn_fusion::stream::Context<TtHandle>,
        execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
    ) {
        let zeros = match &*self {
            TtOptimization::AddRelu { zeros, .. } | TtOptimization::Relu { zeros, .. } => zeros,
            TtOptimization::Chain(m) => {
                let scalars = &context.scalars;
                let bound = m.bind(|id| {
                    scalars
                        .get(&burn_fusion::stream::ScalarId { value: id })
                        .copied()
                });
                match bound {
                    Some(bound) if chain_runs(m, &bound, context) => {
                        execute_chain(m, &bound, context, execution)
                    }
                    _ => run_unfused(m.num_ops, context, execution),
                }
                return;
            }
            TtOptimization::Dag(m) => return execute_dag(m, context, execution),
        };
        let all_zero = zeros.iter().all(|&id| {
            matches!(
                context.scalars.get(&burn_fusion::stream::ScalarId { value: id }),
                Some(burn_ir::ScalarIr::Float(v)) if v.to_bits() == 0
            )
        });
        if !all_zero {
            // `relu(x)` is `mask_fill(x, x <= 0, 0)`; `thresholded_relu(x, alpha)` and
            // `mask_fill(x, x <= t, v)` have the same shape with other scalars.
            run_unfused(self.len(), context, execution);
            return;
        }
        match self {
            TtOptimization::AddRelu { lhs, rhs, out, .. } => {
                count("tt_add_relu");
                let lhs_global = global(context, lhs);
                let rhs_global = global(context, rhs);
                let out_global = global(context, out);

                let lhs_tensor = context.handles.get_float_tensor::<TtBackend>(&lhs_global);
                let rhs_tensor = context.handles.get_float_tensor::<TtBackend>(&rhs_global);

                let result = if lhs_tensor.storage_format() != crate::storage::StorageFormat::F32
                    || rhs_tensor.storage_format() != crate::storage::StorageFormat::F32
                {
                    let sum =
                        <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_add(
                            lhs_tensor, rhs_tensor,
                        );
                    <TtBackend as burn_backend::ops::ActivationOps<TtBackend>>::relu(sum)
                } else {
                    let _op = crate::report::enter("add_relu", true);
                    crate::ops::float::float_add_relu(lhs_tensor, rhs_tensor)
                };

                context
                    .handles
                    .register_float_tensor::<TtBackend>(&out_global.id, result);
            }
            TtOptimization::Chain(_) | TtOptimization::Dag(_) => {
                unreachable!("chains and graphs return above")
            }
            TtOptimization::Relu { input, out, .. } => {
                count("tt_relu");
                let in_global = global(context, input);
                let out_global = global(context, out);

                let in_tensor = context.handles.get_float_tensor::<TtBackend>(&in_global);
                let result =
                    <TtBackend as burn_backend::ops::ActivationOps<TtBackend>>::relu(in_tensor);

                context
                    .handles
                    .register_float_tensor::<TtBackend>(&out_global.id, result);
            }
        }
    }

    fn to_state(&self) -> TtOptimizationState {
        match self {
            TtOptimization::AddRelu {
                lhs,
                rhs,
                out,
                zeros,
                num_ops,
            } => TtOptimizationState::AddRelu {
                lhs: lhs.clone(),
                rhs: rhs.clone(),
                out: out.clone(),
                zeros: zeros.clone(),
                num_ops: *num_ops,
            },
            TtOptimization::Relu {
                input,
                out,
                zeros,
                num_ops,
            } => TtOptimizationState::Relu {
                input: input.clone(),
                out: out.clone(),
                zeros: zeros.clone(),
                num_ops: *num_ops,
            },
            TtOptimization::Chain(m) => TtOptimizationState::Chain(m.clone()),
            TtOptimization::Dag(m) => TtOptimizationState::Dag(m.clone()),
        }
    }

    fn from_state(_device: &TtDevice, state: TtOptimizationState) -> Self {
        match state {
            TtOptimizationState::AddRelu {
                lhs,
                rhs,
                out,
                zeros,
                num_ops,
            } => TtOptimization::AddRelu {
                lhs,
                rhs,
                out,
                zeros,
                num_ops,
            },
            TtOptimizationState::Relu {
                input,
                out,
                zeros,
                num_ops,
            } => TtOptimization::Relu {
                input,
                out,
                zeros,
                num_ops,
            },
            TtOptimizationState::Chain(m) => TtOptimization::Chain(m),
            TtOptimizationState::Dag(m) => TtOptimization::Dag(m),
        }
    }
}

/// Whether element-wise graphs reach past one shape ([`dag`], G2.2): on,
/// `TT_CHAIN_REACH=0` off (G2.1's graphs; an A/B in one build).
pub(crate) fn chain_reach() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_CHAIN_REACH").map_or(true, |v| v != "0"))
}

/// Whether element-wise graphs fuse ([`dag`]): on, `TT_CHAIN_FUSION=0` off (an A/B in one build).
fn chain_fusion() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_CHAIN_FUSION").map_or(true, |v| v != "0"))
}

#[derive(Debug)]
pub struct TtFusionRuntime;

impl FusionRuntime for TtFusionRuntime {
    type OptimizationState = TtOptimizationState;
    type Optimization = TtOptimization;
    type FusionHandle = TtHandle;
    type FusionDevice = TtDevice;

    fn fusers(_device: TtDevice) -> Vec<Box<dyn OperationFuser<Self::Optimization>>> {
        let mut fusers: Vec<Box<dyn OperationFuser<Self::Optimization>>> = vec![
            Box::new(ElementWiseFuser::default()),
            Box::new(ChainFuser::new(&chain::SILU_MUL)),
            Box::new(ChainFuser::new(&chain::RMS_NORM)),
            Box::new(ChainFuser::new(&chain::MUL_ADD)),
            Box::new(ChainFuser::new(&chain::L2_CLIP)),
            Box::new(ChainFuser::new(&chain::SOFTMAX)),
            Box::new(ChainFuser::new(&chain::SCALED_SOFTMAX)),
            Box::new(ChainFuser::new(&chain::PICK_NORMALIZE)),
            Box::new(ChainFuser::new(&chain::PICK_RENORMALIZE)),
            Box::new(ChainFuser::new(&chain::SUM_PRODUCTS)),
        ];
        if chain_fusion() {
            fusers.push(Box::new(DagFuser::default()));
        }
        fusers
    }
}

impl FusionBackend for TtBackend {
    type FusionRuntime = TtFusionRuntime;
    type FullPrecisionBackend = TtBackend;

    fn cast_float(tensor: FloatTensor<Self>, dtype: DType) -> Self::Handle {
        TtHandle::Tensor(crate::ops::cast_native(tensor, dtype))
    }
}
