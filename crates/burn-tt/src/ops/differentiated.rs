//! The ops of this crate that Burn has no method for, on `Autodiff` over one of the card's backends.
//!
//! Such an op is a function generic over Burn's backends ([`card_op`](super::card_op)). On `Autodiff` it runs the same
//! op on the backend below and records how its gradients are made ([`Differentiated`]), as `burn-autodiff` does for
//! Burn's own ops. What it keeps for the backward pass is what the gradients that are wanted read, and no more: a
//! frozen weight's product keeps the weight and not its activations.

use std::fmt::Debug;

use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::{
    BalancedCheckpointing, CheckpointStrategy, NoCheckpointing,
};
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_autodiff::{Autodiff, NodeId};
use burn_backend::tensor::FloatTensor;
use burn_backend::Backend;
use burn_tensor::{Tensor, TensorPrimitive};

use super::card_op::{cast, is};
#[cfg(feature = "fusion")]
use crate::Tt;
use crate::TtBackend;

/// An op's result, and what its forward pass made that its gradients read.
pub(crate) struct Made<B: Backend> {
    pub(crate) out: FloatTensor<B>,
    pub(crate) kept: Vec<FloatTensor<B>>,
}

impl<B: Backend> Made<B> {
    /// A result whose gradients read the inputs alone.
    pub(crate) fn of(out: FloatTensor<B>) -> Self {
        let kept = Vec::new();
        Self { out, kept }
    }
}

/// An op of `N` float tensors and one float result, and its gradients.
pub(crate) trait Differentiated<const N: usize>: Clone + Debug + Send + 'static {
    /// The op on a backend without gradients. `None` where it is refused.
    fn forward<B: Backend>(&self, inputs: [FloatTensor<B>; N]) -> Option<Made<B>>;

    /// Whether there is a gradient for each of the `wanted` inputs. Where there is not, the op is refused, and its
    /// caller composes it.
    fn gives(&self, _wanted: [bool; N]) -> bool {
        true
    }

    /// Which inputs the gradients of the `wanted` ones read.
    fn reads(&self, wanted: [bool; N]) -> [bool; N];

    /// The gradients of the `wanted` inputs, from the result's `grad`, the inputs that [`Self::reads`] named and
    /// what the forward pass `kept`.
    fn backward<B: Backend>(
        &self,
        inputs: [Option<FloatTensor<B>>; N],
        kept: Vec<FloatTensor<B>>,
        grad: FloatTensor<B>,
        wanted: [bool; N],
    ) -> [Option<FloatTensor<B>>; N];
}

/// `op` on `inputs`, where `A` is `Autodiff` over one of the card's backends; `None` on another backend, and where the
/// op is refused.
pub(crate) fn differentiated<A: Backend, const N: usize>(
    op: &impl Differentiated<N>,
    inputs: [FloatTensor<A>; N],
) -> Option<FloatTensor<A>> {
    let mut inputs = Some(inputs);
    macro_rules! over {
        ($($inner:ty, $strategy:ty;)*) => {$(
            if is::<A, Autodiff<$inner, $strategy>>() {
                let inputs = cast(inputs.take()?)?;
                return cast(recorded::<$inner, $strategy, N>(op, inputs)?);
            }
        )*};
    }
    over! {
        TtBackend, NoCheckpointing;
        TtBackend, BalancedCheckpointing;
    }
    #[cfg(feature = "fusion")]
    over! {
        Tt, NoCheckpointing;
        Tt, BalancedCheckpointing;
    }
    None
}

/// The op below `Autodiff`, with its step of the backward pass where a gradient is wanted.
fn recorded<B: Backend, C: CheckpointStrategy, const N: usize>(
    op: &impl Differentiated<N>,
    inputs: [FloatTensor<Autodiff<B, C>>; N],
) -> Option<FloatTensor<Autodiff<B, C>>> {
    let wanted = std::array::from_fn(|i| inputs[i].is_tracked());
    if !op.gives(wanted) {
        return None;
    }
    let Made { out, kept: made } =
        op.forward::<B>(inputs.each_ref().map(|x| x.primitive.clone()))?;
    let nodes = inputs.each_ref().map(|x| x.node.clone());
    let prepared = Backward::<B, N>::prepare::<C>(Step(op.clone()), nodes);
    Some(match prepared.compute_bound().stateful() {
        OpsKind::Tracked(mut step) => {
            let reads = op.reads(wanted);
            let kept = std::array::from_fn(|i| reads[i].then(|| step.checkpoint(&inputs[i])));
            step.finish((kept, made), out)
        }
        OpsKind::UnTracked(step) => step.finish(out),
    })
}

#[derive(Debug)]
struct Step<O>(O);

impl<B: Backend, O: Differentiated<N>, const N: usize> Backward<B, N> for Step<O> {
    type State = ([Option<NodeId>; N], Vec<FloatTensor<B>>);

    fn backward(
        self,
        ops: Ops<Self::State, N>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let grad = grads.consume::<B>(&ops.node);
        let (inputs, made) = ops.state;
        let inputs = inputs
            .map(|kept| kept.map(|id| checkpointer.retrieve_node_output::<FloatTensor<B>>(id)));
        let wanted = ops.parents.each_ref().map(Option::is_some);
        let made = self.0.backward::<B>(inputs, made, grad, wanted);
        for (parent, made) in ops.parents.into_iter().zip(made) {
            if let Some(parent) = parent {
                let made = made.expect("a gradient for each input that wants one");
                grads.register::<B>(parent.id, made);
            }
        }
    }
}

/// Burn's tensor of a primitive, for a gradient written in Burn's operations.
pub(crate) fn tensor<B: Backend, const D: usize>(x: FloatTensor<B>) -> Tensor<B, D> {
    Tensor::from_primitive(TensorPrimitive::Float(x))
}

/// The primitive of a float tensor.
pub(crate) fn primitive<B: Backend, const D: usize>(x: Tensor<B, D>) -> FloatTensor<B> {
    x.into_primitive().tensor()
}
