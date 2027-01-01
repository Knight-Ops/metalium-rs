//! Fusion runtime and backend implementation for Tenstorrent Blackhole.

pub mod chain;
pub(crate) mod custom;
pub mod dag;
pub mod eltwise;

mod execute;

use execute::Run;

use crate::config::BurnTtConfig;
use crate::{TtBackend, TtDevice, TtHandle};
use burn_backend::tensor::FloatTensor;
use burn_backend::DType;
use burn_fusion::{FusionBackend, FusionRuntime, NumOperations, OperationFuser, Optimization};
use burn_ir::TensorIr;
use chain::{ChainFuser, ChainMatch};
use dag::{DagFuser, DagMatch};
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
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .entry(name)
        .or_default() += 1;
}

/// Number of times the optimization named `name` (`tt_add_relu`, `tt_relu`, `tt_sigmoid`,
/// `tt_silu`, `tt_silu_mul`) has run fused.
pub fn fused_count(name: &str) -> usize {
    FUSED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|m| m.get(name).copied())
        .unwrap_or(0)
}

/// Every optimization that has run fused, by name, with its count, sorted by name.
pub fn fused_counts() -> Vec<(&'static str, usize)> {
    let mut all: Vec<_> = FUSED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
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
    *FUSED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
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
    use burn_fusion::Client;
    registered(native, Client::change_client_float::<TtBackend>)
}

/// [`register_float_tensor`] for an int tensor: the inverse of [`resolve_int_tensor`].
pub(crate) fn register_int_tensor(
    native: crate::TtTensor,
) -> burn_fusion::FusionTensor<TtFusionRuntime> {
    use burn_fusion::Client;
    registered(native, Client::change_client_int::<TtBackend>)
}

/// `native` put in the handles, and taken by `change` into this thread's stream.
fn registered(
    native: crate::TtTensor,
    change: impl FnOnce(
        TensorIr,
        burn_fusion::Client<TtFusionRuntime>,
        burn_fusion::Client<TtFusionRuntime>,
        burn_fusion::stream::StreamId,
    ) -> burn_fusion::FusionTensor<TtFusionRuntime>,
) -> burn_fusion::FusionTensor<TtFusionRuntime> {
    use burn_backend::TensorMetadata;
    let client = burn_fusion::get_client::<TtBackend>(&native.device);
    let (shape, dtype) = (native.shape(), native.dtype());
    let id = client.register_tensor_handle(crate::TtHandle::Tensor(native));
    let tensor = TensorIr {
        id,
        shape,
        dtype,
        status: burn_ir::TensorStatus::ReadWrite,
    };
    let stream = burn_fusion::stream::StreamId::current();
    change(tensor, client.clone(), client, stream)
}

/// A fused pattern. `zeros` are the runtime scalars (relative ids) the match took to be `+0.0`:
/// the fuser sees every scalar as an id whose value is bound only at execution, so
/// [`Optimization::execute`] checks them and runs the original operations when one differs.
#[derive(Clone, Debug, Serialize, Deserialize)]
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
    Chain(Box<ChainMatch>),
    /// A [`dag`] graph of element-wise ops.
    Dag(Box<DagMatch>),
}

impl NumOperations for TtOptimization {
    fn len(&self) -> usize {
        match self {
            TtOptimization::AddRelu { num_ops, .. } | TtOptimization::Relu { num_ops, .. } => {
                *num_ops
            }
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

impl Optimization<TtFusionRuntime> for TtOptimization {
    fn execute(
        &mut self,
        context: &mut burn_fusion::stream::Context<TtHandle>,
        execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
    ) {
        let len = self.len();
        let mut run = Run::new(context, execution);
        match &*self {
            // `relu(x)` is `mask_fill(x, x <= 0, 0)`; `thresholded_relu(x, alpha)` and
            // `mask_fill(x, x <= t, v)` have the same shape with other scalars.
            Self::AddRelu { zeros, .. } | Self::Relu { zeros, .. } if !run.all_zero(zeros) => {
                run.as_recorded(0..len);
            }
            Self::AddRelu { lhs, rhs, out, .. } => run.add_relu(lhs, rhs, out),
            Self::Relu { input, out, .. } => run.relu(input, out),
            Self::Chain(m) => run.chain(m),
            Self::Dag(m) => run.graph(m),
        }
    }

    fn to_state(&self) -> Self {
        self.clone()
    }

    fn from_state(_device: &TtDevice, state: Self) -> Self {
        state
    }
}

/// Whether element-wise graphs reach past one shape ([`dag`]): `TT_CHAIN_REACH=0` keeps them to one.
pub(crate) fn chain_reach() -> bool {
    BurnTtConfig::get().chain_reach
}

#[derive(Debug)]
pub struct TtFusionRuntime;

impl FusionRuntime for TtFusionRuntime {
    type OptimizationState = TtOptimization;
    type Optimization = TtOptimization;
    type FusionHandle = TtHandle;
    type FusionDevice = TtDevice;

    fn fusers(_device: TtDevice) -> Vec<Box<dyn OperationFuser<Self::Optimization>>> {
        // Made with a device's first op, on the thread that runs them all.
        crate::scope::stream::runs_ops();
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
        if BurnTtConfig::get().chain_fusion {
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
