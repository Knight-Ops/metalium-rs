//! Cross-entropy with a gradient of its own.
//!
//! Burn's `Autodiff` composes the loss from tracked operations, each a pass over `[rows, classes]`, which for a
//! language model is the largest tensor of the step. [`cross_entropy`] keeps the exponentials and their sums from the
//! forward pass, and its backward pass is two passes: the probabilities, scaled, and the targets' share taken off.

use burn_backend::tensor::{FloatTensor, IntTensor};
use burn_backend::{Backend, DType};
use burn_tensor::{IndexingUpdateOp, Int, Tensor};

use super::card_op::cast;
use super::differentiated::{differentiated, primitive, tensor, Differentiated, Made};
use super::rounded::to;

/// `-ln(softmax(logits)[target])` of each row: `[rows, classes]` logits and a class for each row give `[rows]` losses,
/// in F32, on any backend. In F32 they are Burn's `log_softmax` and `gather`, bit for bit.
///
/// The caller reduces them: `.mean()` is Burn's `CrossEntropyLoss` without weights. To leave rows out, fill their
/// losses with zero (`mask_fill`) before the sum; their targets must still be classes.
pub fn cross_entropy<B: Backend>(logits: Tensor<B, 2>, targets: Tensor<B, 1, Int>) -> Tensor<B, 1> {
    let [rows, _] = logits.dims();
    assert_eq!(
        targets.dims(),
        [rows],
        "cross_entropy: a target for each row"
    );
    let targets = targets.reshape([rows, 1]);
    let op = CrossEntropy {
        targets: targets.clone().into_primitive(),
        of: logits.dtype(),
    };
    let losses = match differentiated::<B, 1>(&op, [primitive(logits.clone())]) {
        Some(out) => tensor(out),
        None => Parts::of(to(logits, DType::F32), targets).losses,
    };
    losses.reshape([rows])
}

/// What the loss is made of. With `m` a row's maximum: `exp(z - m)`, its sum over the row, and `ln(sum) - (z_t - m)`.
struct Parts<B: Backend> {
    exp: Tensor<B, 2>,
    sum: Tensor<B, 2>,
    losses: Tensor<B, 2>,
}

impl<B: Backend> Parts<B> {
    fn of(logits: Tensor<B, 2>, targets: Tensor<B, 2, Int>) -> Self {
        let max = logits.clone().max_dim(1);
        let picked = logits.clone().gather(1, targets) - max.clone();
        let exp = (logits - max).exp();
        let sum = exp.clone().sum_dim(1);
        let losses = sum.clone().log() - picked;
        Self { exp, sum, losses }
    }
}

/// [`cross_entropy`]'s op: `targets` is the `[rows, 1]` int primitive of the backend below `Autodiff`, `of` the logits'
/// dtype.
#[derive(Clone, Debug)]
struct CrossEntropy<I> {
    targets: I,
    of: DType,
}

impl<I: Clone + std::fmt::Debug + Send + 'static> CrossEntropy<I> {
    fn targets<B: Backend>(&self) -> Tensor<B, 2, Int> {
        let targets = cast::<I, IntTensor<B>>(self.targets.clone());
        Tensor::from_primitive(targets.expect("`Autodiff` has its inner backend's ints"))
    }
}

impl<I: Clone + std::fmt::Debug + Send + 'static> Differentiated<1> for CrossEntropy<I> {
    fn forward<B: Backend>(&self, [logits]: [FloatTensor<B>; 1]) -> Option<Made<B>> {
        let parts = Parts::<B>::of(to(tensor(logits), DType::F32), self.targets());
        Some(Made {
            out: primitive(parts.losses),
            kept: vec![primitive(parts.exp), primitive(parts.sum)],
        })
    }

    fn reads(&self, _wanted: [bool; 1]) -> [bool; 1] {
        [false]
    }

    /// `g (softmax(z) - onehot(t))`, with `g` a row's gradient.
    fn backward<B: Backend>(
        &self,
        _inputs: [Option<FloatTensor<B>>; 1],
        kept: Vec<FloatTensor<B>>,
        grad: FloatTensor<B>,
        _wanted: [bool; 1],
    ) -> [Option<FloatTensor<B>>; 1] {
        let [exp, sum] = <[_; 2]>::try_from(kept)
            .expect("the forward pass kept two tensors")
            .map(tensor::<B, 2>);
        let grad = tensor::<B, 2>(grad);
        let all = exp * (grad.clone() / sum);
        let made = all.scatter(1, self.targets(), grad.neg(), IndexingUpdateOp::Add);
        [Some(primitive(to(made, self.of)))]
    }
}
