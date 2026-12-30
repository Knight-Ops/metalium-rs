//! A module's values copied from one backend to another.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};

/// The values of every float parameter a visit has reached, in its order.
#[derive(Default)]
pub(crate) struct Values(Vec<TensorData>);

impl<B: Backend> ModuleVisitor<B> for Values {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        self.0.push(param.val().into_data());
    }
}

/// The dtype [`Values::fill`] makes parameters in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FilledIn {
    /// Each value's own.
    Own,
    /// The device's default float.
    Default,
}

impl Values {
    /// `target` with these values, in the order it is walked: as many parameters, of the same shapes.
    pub(crate) fn fill<B: Backend, M: Module<B>>(self, target: M, dtype: FilledIn) -> M {
        let mut fill = Fill(self.0.into_iter(), dtype);
        let filled = target.map(&mut fill);
        assert!(fill.0.next().is_none(), "as many parameters");
        filled
    }
}

struct Fill(std::vec::IntoIter<TensorData>, FilledIn);

impl<B: Backend> ModuleMapper<B> for Fill {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let data = self.0.next().expect("as many parameters");
        param.map(|t| {
            assert_eq!(t.dims().to_vec(), data.shape.to_vec(), "the same shapes");
            let dtype = data.dtype;
            match self.1 {
                FilledIn::Own => Tensor::from_data(data, (&t.device(), dtype)),
                FilledIn::Default => Tensor::from_data(data, &t.device()),
            }
        })
    }
}
