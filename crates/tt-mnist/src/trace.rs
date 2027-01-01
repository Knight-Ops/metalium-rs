//! A Burn model and its optimizer as the state of a traced training step, and its tensors as the card's.
//!
//! For `Autodiff` over either of burn-tt's backends ([`NativeBackend`]): `TtBackend`, and `Tt`, whose ops are
//! fused.

use burn::module::{
    AutodiffModule, Module, ModuleMapper, ModuleVisitor, Param, ParamId, Parameter,
};
use burn::optim::Optimizer;
use burn::record::{FullPrecisionSettings, Record};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Bool, Int, Tensor, TensorPrimitive};
use burn_tt::{NativeBackend, StepState, TtDevice, TtTensor};

/// What trains on a card: `Autodiff` over `TtBackend` or over `Tt`.
pub trait TrainingBackend:
    AutodiffBackend<InnerBackend: NativeBackend> + Backend<Device = TtDevice>
{
}

impl<B> TrainingBackend for B where
    B: AutodiffBackend<InnerBackend: NativeBackend> + Backend<Device = TtDevice>
{
}
use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;

/// A model and its optimizer, as the state that a traced training step carries
/// ([`burn_tt::TracedTrainingStep`]).
#[derive(Debug)]
pub struct Trained<B, M, O> {
    pub model: M,
    pub optim: O,
    backend: PhantomData<B>,
}

impl<B, M, O> Trained<B, M, O> {
    pub fn new(model: M, optim: O) -> Self {
        Trained {
            model,
            optim,
            backend: PhantomData,
        }
    }
}

/// Another model of the same tensors, whose running statistics (`RunningState`) are its own: a module's clone shares
/// them, and a forward pass of either would move both.
impl<B, M, O> Clone for Trained<B, M, O>
where
    B: AutodiffBackend,
    M: AutodiffModule<B>,
    O: Clone,
{
    fn clone(&self) -> Self {
        let mut params = Parameters(HashMap::new());
        self.model.visit(&mut params);
        // Made anew, all of it, and then each parameter the original's again, with what it has besides its tensor.
        let model = M::from_inner(self.model.valid()).map(&mut params);
        Trained::new(model, self.optim.clone())
    }
}

/// A module's parameters by id, to be put in the place of another module's. Of no one type: a visitor meets
/// parameters of every rank and kind, each a type of its own.
struct Parameters(HashMap<ParamId, Box<dyn Any>>);

impl Parameters {
    fn in_place_of<T: Parameter + 'static>(&mut self, of: Param<T>) -> Param<T> {
        let kept = self
            .0
            .get(&of.id)
            .and_then(|p| p.downcast_ref::<Param<T>>());
        kept.cloned().unwrap_or(of)
    }
}

impl<B: Backend> ModuleVisitor<B> for Parameters {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        self.0.insert(param.id, Box::new(param.clone()));
    }
    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<B, D, Int>>) {
        self.0.insert(param.id, Box::new(param.clone()));
    }
    fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<B, D, Bool>>) {
        self.0.insert(param.id, Box::new(param.clone()));
    }
}

impl<B: Backend> ModuleMapper<B> for Parameters {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        self.in_place_of(param)
    }
    fn map_int<const D: usize>(
        &mut self,
        param: Param<Tensor<B, D, Int>>,
    ) -> Param<Tensor<B, D, Int>> {
        self.in_place_of(param)
    }
    fn map_bool<const D: usize>(
        &mut self,
        param: Param<Tensor<B, D, Bool>>,
    ) -> Param<Tensor<B, D, Bool>> {
        self.in_place_of(param)
    }
}

/// The tensors that `record` holds, in the order of its fields.
fn tensors_of<B: Backend>(record: impl Record<B>) -> Vec<TtTensor> {
    burn_tt::tensors_read_by(|| drop(record.into_item::<FullPrecisionSettings>()))
}

impl<B, M, O, R> StepState for Trained<B, M, O>
where
    B: TrainingBackend,
    M: AutodiffModule<B>,
    O: Optimizer<M, B>,
    O::Record: IntoIterator<Item = (ParamId, R)>,
    R: Record<B>,
{
    /// The model's parameters and running statistics, then what the optimizer keeps for each parameter.
    fn tensors(&self) -> Vec<TtTensor> {
        let mut all = tensors_of::<B>(self.model.clone().into_record());
        let kept: BTreeMap<ParamId, R> = self.optim.to_record().into_iter().collect();
        all.extend(kept.into_values().flat_map(tensors_of::<B>));
        all
    }
}

/// Every float parameter's `TtTensor`, by its `ParamId`.
fn parameters<M: Module<B>, B: TrainingBackend>(model: &M) -> BTreeMap<ParamId, TtTensor> {
    let mut collector = ParamCollector {
        params: BTreeMap::new(),
    };
    model.visit(&mut collector);
    collector.params
}

struct ParamCollector {
    params: BTreeMap<ParamId, TtTensor>,
}

impl<B: TrainingBackend> ModuleVisitor<B> for ParamCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        self.params.insert(param.id, primitive_float(param.val()));
    }
}

/// Collects `(new_param, orig_param)` pairs across all parameters of a model,
/// matching them by their unique `ParamId`.
///
/// What a data-parallel step's capture writes back in place (`burn_tt::GroupTrace`): one card's step carries its
/// state itself ([`Trained`]).
pub fn collect_parameter_updates<M: Module<B>, B: TrainingBackend>(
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
/// Must be called before a capture (`burn_tt::GroupTrace`), so that it records no upload from the host.
pub fn ensure_resident<M: Module<B>, B: TrainingBackend>(model: &M) {
    for prim in parameters(model).values() {
        prim.ensure_resident();
    }
}

/// The device tensor of an autodiff float tensor, without its graph. On `Tt`, what its stream holds has run.
pub fn primitive_float<B: TrainingBackend, const D: usize>(t: Tensor<B, D>) -> TtTensor {
    B::InnerBackend::float_native(t.inner().into_primitive().tensor())
}

/// [`primitive_float`] of an int tensor.
pub fn primitive_int<B: TrainingBackend, const D: usize>(t: Tensor<B, D, Int>) -> TtTensor {
    B::InnerBackend::int_native(t.inner().into_primitive())
}

/// A device tensor, such as an input of a traced step, as an autodiff tensor: the inverse of [`primitive_float`].
pub fn tensor_float<B: TrainingBackend, const D: usize>(t: &TtTensor) -> Tensor<B, D> {
    let t = B::InnerBackend::float_from_native(t.clone());
    Tensor::from_inner(Tensor::from_primitive(TensorPrimitive::Float(t)))
}

/// [`tensor_float`] of an int tensor.
pub fn tensor_int<B: TrainingBackend, const D: usize>(t: &TtTensor) -> Tensor<B, D, Int> {
    let t = B::InnerBackend::int_from_native(t.clone());
    Tensor::from_inner(Tensor::from_primitive(t))
}
