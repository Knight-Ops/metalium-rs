//! Widening a checkpoint's parameters to F32, exactly: on the parameter's device, or on the host.

use burn::module::{ModuleMapper, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

/// Widens every float parameter to F32 by a cast on its device, which holds the result from then on.
pub(crate) struct ToF32;

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(DType::F32))
    }
}

/// Widens every float parameter to F32 on its data. A freshly loaded burn-tt tensor is still on the
/// host, and the widened one stays there until its first use uploads it, so a parameter that is
/// stored in another format next never reaches the card in F32. [`ToF32`] uploads its result at once:
/// for a model whose F32 matrices do not fit the card together, every one of them queued.
pub(crate) struct ToF32OnHost;

impl<B: Backend> ModuleMapper<B> for ToF32OnHost {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| {
            if t.dtype() == DType::F32 {
                return t;
            }
            let device = t.device();
            Tensor::from_data(t.into_data().convert::<f32>(), (&device, DType::F32))
        })
    }
}
