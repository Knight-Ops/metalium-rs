//! burn-tt's custom ops (`top_k_ids`, `matmul_routed`, `attention_sinks`: none composes a Burn
//! method) in `Tt`'s fusion stream: registered with their inputs and outputs, and run on
//! `TtBackend`'s tensors, in order with the rest, when the stream reaches them. No fuser matches
//! them; they keep `Tt` on the ops `TtBackend` runs.

use std::sync::Arc;

use burn_backend::{DType, Shape};
use burn_fusion::stream::{Operation, OperationStreams};
use burn_fusion::FusionTensor;
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};

use super::TtFusionRuntime;
use crate::TtHandle;

/// What runs a custom op: its inputs read from, and its outputs registered in, the handles.
pub(crate) type Run = Arc<dyn Fn(&CustomOpIr, &mut HandleContainer<TtHandle>) + Send + Sync>;

struct Custom {
    desc: CustomOpIr,
    run: Run,
}

impl std::fmt::Debug for Custom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Custom({})", self.desc.id)
    }
}

impl Operation<TtFusionRuntime> for Custom {
    fn execute(&self, handles: &mut HandleContainer<TtHandle>) {
        (self.run)(&self.desc, handles);
    }
}

/// `inputs` into the stream as one custom op named `id` (`burn-tt:<op>`, and what tells two of one
/// name apart where that is not in their tensors), its outputs of `outputs`' shapes and dtypes made
/// by `run` when the stream reaches it.
pub(crate) fn register(
    id: String,
    inputs: Vec<FusionTensor<TtFusionRuntime>>,
    outputs: &[(Shape, DType)],
    run: Run,
) -> Vec<FusionTensor<TtFusionRuntime>> {
    let client = inputs[0].client.clone();
    let streams = OperationStreams::with_inputs(inputs.iter());
    let outs = outputs
        .iter()
        .map(|(shape, dtype)| TensorIr::uninit(client.create_empty_handle(), shape.clone(), *dtype))
        .collect();
    let desc = CustomOpIr {
        id,
        inputs: inputs
            .into_iter()
            .map(burn_fusion::FusionTensor::into_ir)
            .collect(),
        outputs: outs,
    };
    client.register(
        streams,
        OperationIr::Custom(desc.clone()),
        Custom { desc, run },
    )
}
