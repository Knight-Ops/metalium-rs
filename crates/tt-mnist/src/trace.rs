//! Generalized parameter collection and utilities for traced execution in Burn models.

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::tensor::backend::AutodiffBackend;
use burn_tt::{TtBackend, TtTensor};
use std::collections::BTreeMap;

/// Every float parameter's `TtTensor`, by its `ParamId`.
fn parameters<M: Module<B>, B: AutodiffBackend<InnerBackend = TtBackend>>(
    model: &M,
) -> BTreeMap<ParamId, TtTensor> {
    let mut collector = ParamCollector {
        params: BTreeMap::new(),
    };
    model.visit(&mut collector);
    collector.params
}

struct ParamCollector {
    params: BTreeMap<ParamId, TtTensor>,
}

impl<B: AutodiffBackend<InnerBackend = TtBackend>> ModuleVisitor<B> for ParamCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<burn::tensor::Tensor<B, D>>) {
        self.params.insert(param.id, primitive_float(param.val()));
    }
}

/// Collects `(new_param, orig_param)` pairs across all parameters of a model,
/// matching them by their unique `ParamId`.
///
/// This is used by `TracedTrainingStep::capture` to record on-device `copy_into`
/// operations that write optimizer updates back into persistent parameter buffers in-place.
pub fn collect_parameter_updates<M: Module<B>, B: AutodiffBackend<InnerBackend = TtBackend>>(
    old_model: &M,
    new_model: &M,
) -> Vec<(TtTensor, TtTensor)> {
    let (old, mut new) = (parameters(old_model), parameters(new_model));
    let mut updates = Vec::new();
    for (id, orig_param) in old {
        if let Some(new_param) = new.remove(&id) {
            updates.push((new_param, orig_param));
        }
    }
    updates
}

/// Ensure all parameters of a model are uploaded and resident in GDDR on the device.
///
/// Must be called before `TracedTrainingStep::capture` to guarantee no host-to-device
/// uploads occur during trace recording (which hardware trace capture strictly forbids).
pub fn ensure_resident<M: Module<B>, B: AutodiffBackend<InnerBackend = TtBackend>>(model: &M) {
    for prim in parameters(model).values() {
        prim.ensure_resident();
    }
}

/// Extract underlying `TtTensor` from an autodiff float tensor.
pub fn primitive_float<B: AutodiffBackend<InnerBackend = TtBackend>, const D: usize>(
    t: burn::tensor::Tensor<B, D>,
) -> TtTensor {
    t.inner().into_primitive().tensor()
}

/// Extract underlying `TtTensor` from an autodiff int tensor.
pub fn primitive_int<B: AutodiffBackend<InnerBackend = TtBackend>, const D: usize>(
    t: burn::tensor::Tensor<B, D, burn::tensor::Int>,
) -> TtTensor {
    t.inner().into_primitive()
}
